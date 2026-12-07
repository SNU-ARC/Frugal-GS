import torch
import cpu_adam
from clm_kernels import selective_adam_update


class SelectiveAdam(torch.optim.Adam):
    """
    A custom optimizer that extends the standard Adam optimizer by
    incorporating selective updates.

    This class is useful for situations where only a subset of parameters
    should be updated at each step, such as in sparse models or in cases where
    parameter visibility is controlled by an external mask.

    Additionally, the operations are fused into a single kernel. This optimizer
    leverages the `selective_adam_update` function from a CUDA backend for
    optimized sparse updates.

    This is one of the two optimizers mentioned in the Taming3DGS paper.

    Args:
        params (iterable): Iterable of parameters to optimize or dicts defining parameter groups.
        eps (float): Term added to the denominator to improve numerical stability (default: 1e-8).
        betas (Tuple[float, float]): Coefficients used for computing running averages of gradient and its square (default: (0.9, 0.999)).

    Examples:

        >>> N = 100
        >>> param = torch.randn(N, requires_grad=True)
        >>> optimizer = SelectiveAdam([param], eps=1e-8, betas=(0.9, 0.999))
        >>> visibility_mask = torch.cat([torch.ones(50), torch.zeros(50)])  # Visible first half, hidden second half

        >>> # Forward pass
        >>> loss = torch.sum(param ** 2)

        >>> # Backward pass
        >>> loss.backward()

        >>> # Optimization step with selective updates
        >>> optimizer.step(visibility=visibility_mask)

    """

    def __init__(self, params, eps, betas):
        super().__init__(params=params, eps=eps, betas=betas)

    @torch.no_grad()
    def step(self, visibility):
        N = visibility.numel()
        for group in self.param_groups:
            lr = group["lr"]
            eps = group["eps"]
            beta1, beta2 = group["betas"]

            assert len(group["params"]) == 1, "more than one tensor in group"
            param = group["params"][0]
            if param.grad is None:
                continue

            # Lazy state initialization
            state = self.state[param]
            if len(state) == 0:
                state["step"] = torch.tensor(0.0, dtype=torch.float32)
                state["exp_avg"] = torch.zeros_like(
                    param, memory_format=torch.preserve_format
                )
                state["exp_avg_sq"] = torch.zeros_like(
                    param, memory_format=torch.preserve_format
                )

            stored_state = self.state.get(param, None)
            exp_avg = stored_state["exp_avg"]
            exp_avg_sq = stored_state["exp_avg_sq"]
            M = param.numel() // N

            selective_adam_update(
                param,
                param.grad,
                exp_avg,
                exp_avg_sq,
                visibility,
                lr,
                beta1,
                beta2,
                eps,
                N,
                M,
            )

class SparseAdam(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        bias_correction=True,
    ):
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            bias_correction=bias_correction,
        )
        super().__init__(params, defaults)

    def _init_state(self, param):
        state = self.state[param]
        if len(state) == 0:
            state["step"] = 0
            state["exp_avg"] = torch.zeros_like(
                param, memory_format=torch.preserve_format
            )
            state["exp_avg_sq"] = torch.zeros_like(
                param, memory_format=torch.preserve_format
            )
        return state

    @torch.no_grad()
    def step(self, closure=None, visibility=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if visibility.dtype != torch.bool:
            visibility = visibility.to(torch.bool)

        visible_idx = torch.nonzero(visibility, as_tuple=False).squeeze(-1)
        if visible_idx.numel() == 0:
            return loss

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            bias_correction = group["bias_correction"]

            param = group["params"][0]
            if param.grad is None:
                continue

            grad = param.grad

            state = self._init_state(param)
            state["step"] += 1
            step_t = state["step"]

            exp_avg = state["exp_avg"]
            exp_avg_sq = state["exp_avg_sq"]

            p_sel = param.index_select(0, visible_idx)
            g_sel = grad.index_select(0, visible_idx)
            m_sel = exp_avg.index_select(0, visible_idx)
            v_sel = exp_avg_sq.index_select(0, visible_idx)

            if weight_decay != 0:
                g_sel = g_sel.add(p_sel, alpha=weight_decay)

            m_sel.mul_(beta1).add_(g_sel, alpha=1.0 - beta1)
            v_sel.mul_(beta2).addcmul_(g_sel, g_sel, value=1.0 - beta2)

            if bias_correction:
                bias_correction1 = 1.0 - beta1**step_t
                bias_correction2 = 1.0 - beta2**step_t
                step_size = lr / bias_correction1
                denom = v_sel.sqrt().div_(bias_correction2**0.5).add_(eps)
            else:
                step_size = lr
                denom = v_sel.sqrt().add_(eps)

            p_sel.addcdiv_(m_sel, denom, value=-step_size)

            param.index_copy_(0, visible_idx, p_sel)
            exp_avg.index_copy_(0, visible_idx, m_sel)
            exp_avg_sq.index_copy_(0, visible_idx, v_sel)

        return loss

class UnifiedAdam(torch.optim.Optimizer):
    """Provide a unified interface for two independent Adam optimizers
    on both GPU and CPU.
    """

    def __init__(
        self,
        params,
        columns_sizes,
        columns_lr,
        lr=1e-3,
        bias_correction=True,
        betas=(0.9, 0.999),
        eps=1e-15,  # NOTE: Adam default eps is 1e-8. It's our intent to use 1e-15 in 3DGS.
        weight_decay=0,
        amsgrad=False,
        adamw_mode=False,
        fp32_optimizer_states=True,
        fused=False,
        sparse=False,
        partial_sparse=False,
    ):
        params_device_dense = []
        params_device_sparse = []
        params_host = []

        self.group_order = [p["name"] for p in params]

        for p in params:
            if p["name"] == "parameters":
                assert p["params"][0].is_pinned()
                p["optimizer_kind"] = "cpu"
                params_host.append(p)
            else:
                assert p["params"][0].is_cuda
                if p.get("sparse", False):
                    p["optimizer_kind"] = "gpu_sparse"
                    params_device_sparse.append(p)
                else:
                    p["optimizer_kind"] = "gpu_dense"
                    params_device_dense.append(p)

        self.gpu_dense_adam = None
        if params_device_dense:
            self.gpu_dense_adam = torch.optim.Adam(
                params_device_dense,
                lr=0.0,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                fused=fused,
            )

        self.gpu_sparse_adam = None
        if params_device_sparse:
            self.gpu_sparse_adam = SparseAdam(
                params_device_sparse,
                lr=0.0,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                bias_correction=bias_correction,
            )

        self.cpu_adam = None
        if params_host:
            self.cpu_adam = cpu_adam.FusedCPUAdam(
                params_host,
                columns_sizes=columns_sizes,
                columns_lr=columns_lr,
                lr=0.0,
                bias_correction=bias_correction,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                amsgrad=amsgrad,
                adamw_mode=adamw_mode,
                fp32_optimizer_states=fp32_optimizer_states,
            )

        self.columns_lr = self.cpu_adam.columns_lr if self.cpu_adam is not None else None

        defaults = dict(
            lr=lr,
            bias_correction=bias_correction,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
            adamw_mode=adamw_mode,
            fp32_optimizer_states=fp32_optimizer_states,
        )

        self.defaults = defaults
        self.refresh_state()

    # def __setstate__(self, state):
    #     super(UnifiedAdam, self).__setstate__(state)

    # def _init_group(self):
    #     pass

    # def __del__(self):
    #     self.cpu_adam.__del__()

    def _iter_optimizers(self):
        return [
            optimizer
            for optimizer in (self.gpu_dense_adam, self.gpu_sparse_adam, self.cpu_adam)
            if optimizer is not None
        ]

    def _iter_named_optimizers(self):
        return [
            ("gpu_dense", self.gpu_dense_adam),
            ("gpu_sparse", self.gpu_sparse_adam),
            ("cpu", self.cpu_adam),
        ]

    def _get_optimizer(self, kind):
        if kind == "gpu_dense":
            assert self.gpu_dense_adam is not None
            return self.gpu_dense_adam
        if kind == "gpu_sparse":
            assert self.gpu_sparse_adam is not None
            return self.gpu_sparse_adam
        if kind == "cpu":
            assert self.cpu_adam is not None
            return self.cpu_adam
        raise ValueError(f"Unknown optimizer kind: {kind}")

    def get_group_optimizer(self, group):
        return self._get_optimizer(group["optimizer_kind"])

    def get_state_dict_for_group(self, group):
        return self.get_group_optimizer(group).state

    def refresh_state(self):
        groups_by_name = {}
        for optimizer in self._iter_optimizers():
            for group in optimizer.param_groups:
                groups_by_name[group["name"]] = group

        self.param_groups = [
            groups_by_name[name] for name in self.group_order if name in groups_by_name
        ]

        state = {}
        for optimizer in self._iter_optimizers():
            state |= optimizer.state
        self.state = state

    def get_all_states(self):
        return [optimizer.state for optimizer in self._iter_optimizers()]

    def get_actual_param_owner(self, param):
        owners = []
        for backend_name, optimizer in self._iter_named_optimizers():
            if optimizer is None:
                continue
            for group in optimizer.param_groups:
                if any(p is param for p in group["params"]):
                    owners.append((backend_name, optimizer, group))

        return owners

    def describe_optimizers(self):
        lines = ["[UnifiedAdam] Active optimizer instances:"]
        for backend_name, optimizer in self._iter_named_optimizers():
            if optimizer is None:
                continue

            lines.append(f"  - {backend_name}:")
            lines.extend([f"    {line}" for line in repr(optimizer).splitlines()])

        return lines

    def describe_param_groups(self):
        lines = ["[UnifiedAdam] Actual optimizer ownership:"]
        for group in self.param_groups:
            param = group["params"][0]
            owners = self.get_actual_param_owner(param)

            if len(owners) == 1:
                backend_name, optimizer, owner_group = owners[0]
                optimizer_name = type(optimizer).__name__
                owner_name = owner_group.get("name", "<unnamed>")
                owner_desc = (
                    f"backend={backend_name}, optimizer={optimizer_name}, "
                    f"owner_group={owner_name}"
                )
            elif len(owners) == 0:
                owner_desc = "backend=<missing>, optimizer=<missing>, owner_group=<missing>"
            else:
                owner_desc = "backend=<ambiguous>, optimizer=<ambiguous>, owner_group={}".format(
                    [owner_group.get("name", "<unnamed>") for _, _, owner_group in owners]
                )

            lines.append(
                "  - {}: {}, device={}, shape={}, lr={:.8g}".format(
                    group["name"],
                    owner_desc,
                    param.device,
                    tuple(param.shape),
                    group["lr"],
                )
            )
        return lines

    def zero_grad_gpu(self, set_to_none=False):
        if self.gpu_dense_adam is not None:
            self.gpu_dense_adam.zero_grad(set_to_none)
        if self.gpu_sparse_adam is not None:
            self.gpu_sparse_adam.zero_grad(set_to_none)

    def zero_grad(self, set_to_none=False):
        self.zero_grad_gpu(set_to_none)
        if self.cpu_adam is not None:
            self.cpu_adam.zero_grad(set_to_none)

    def step_gpu(self, closure=None, visibility=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if self.gpu_dense_adam is not None:
            self.gpu_dense_adam.step()
        if self.gpu_sparse_adam is not None:
            self.gpu_sparse_adam.step(visibility=visibility)
        self.refresh_state()
        return loss

    def step(self, closure=None, visibility=None):
        loss = self.step_gpu(closure=closure, visibility=visibility)
        if self.cpu_adam is not None:
            self.cpu_adam.step()
        self.refresh_state()
        return loss
