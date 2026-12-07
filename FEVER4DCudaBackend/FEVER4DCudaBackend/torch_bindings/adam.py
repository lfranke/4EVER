import torch

from FEVER4DCudaBackend import _C


class ObservationClock:
    # per-primitive Adam clock: update count, visibility estimate, iterations since the last update, and the current visibility mask

    def __init__(self, n_primitives: int, min_visibility: float, ema_decay: float) -> None:
        self.min_visibility = min_visibility
        self.ema_decay = ema_decay
        self.steps = torch.zeros(n_primitives, dtype=torch.int32, device='cuda')
        self.visibility = torch.ones(n_primitives, dtype=torch.float32, device='cuda')
        self.visible = torch.zeros(n_primitives, dtype=torch.bool, device='cuda')
        self.iterations_since_observed = torch.zeros(n_primitives, dtype=torch.int32, device='cuda')

    @property
    def n_primitives(self) -> int:
        return self.steps.shape[0]

    @torch.no_grad()
    def update(self, visible: torch.Tensor) -> None:
        self.visible = visible.contiguous()
        self.steps.add_(self.visible)
        self.visibility.mul_(self.ema_decay).add_(self.visible, alpha=1.0 - self.ema_decay)
        self.iterations_since_observed.add_(1).masked_fill_(self.visible, 0)

    def prune(self, valid_mask: torch.Tensor) -> None:
        self.steps = self.steps[valid_mask].contiguous()
        self.visibility = self.visibility[valid_mask].contiguous()
        self.visible = self.visible[valid_mask].contiguous()
        self.iterations_since_observed = self.iterations_since_observed[valid_mask].contiguous()

    def sort(self, ordering: torch.Tensor) -> None:
        self.steps = self.steps[ordering].contiguous()
        self.visibility = self.visibility[ordering].contiguous()
        self.visible = self.visible[ordering].contiguous()
        self.iterations_since_observed = self.iterations_since_observed[ordering].contiguous()

    def extend(self, n_new: int) -> None:
        self.steps = torch.cat([self.steps, torch.zeros(n_new, dtype=torch.int32, device='cuda')])
        self.visibility = torch.cat([self.visibility, torch.ones(n_new, dtype=torch.float32, device='cuda')])
        self.visible = torch.cat([self.visible, torch.zeros(n_new, dtype=torch.bool, device='cuda')])
        self.iterations_since_observed = torch.cat([self.iterations_since_observed, torch.zeros(n_new, dtype=torch.int32, device='cuda')])

    def reset(self, indices: torch.Tensor) -> None:
        self.steps[indices] = 0
        self.visibility[indices] = 1.0
        self.iterations_since_observed[indices] = 0

    def unobserved(self, max_iterations: int) -> torch.Tensor:
        return self.iterations_since_observed.ge(max_iterations)


class FusedAdam(torch.optim.Adam):
    def __init__(self, params, lr, eps) -> None:
        super().__init__(params=params, lr=lr, eps=eps)

    @torch.no_grad()
    def step(self, observation_clock: ObservationClock | None = None) -> None:
        for group in self.param_groups:
            assert len(group['params']) == 1, 'more than one tensor in group'
            param = group['params'][0]

            if param.grad is None or param.numel() == 0:
                continue

            state = self.state[param]
            if len(state) == 0:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(param)
                state['exp_avg_sq'] = torch.zeros_like(param)

            state['step'] += 1

            # per-primitive groups step in the observation clock, shared parameters (mlp weights) in the global one
            if observation_clock is not None and 'gamma' in group and param.shape[0] == observation_clock.n_primitives:
                _C.adam_step_observation_clock(
                    param.grad,
                    param,
                    state['exp_avg'],
                    state['exp_avg_sq'],
                    observation_clock.visible,
                    observation_clock.steps,
                    observation_clock.visibility,
                    group['lr'],
                    *group['betas'],
                    group['eps'],
                    group['gamma'],
                    observation_clock.min_visibility,
                )
            else:
                _C.adam_step(
                    param.grad,
                    param,
                    state['exp_avg'],
                    state['exp_avg_sq'],
                    state['step'],
                    group['lr'],
                    *group['betas'],
                    group['eps'],
                )
