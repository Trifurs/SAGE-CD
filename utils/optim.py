"""Shared precision, AdamW and warmup/plateau policy for every architecture."""
import copy
import math
import torch

def _finite_number(value, name, *, minimum=0.0, strict=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum or (strict and value == minimum):
        raise ValueError(f"{name} must be a finite number {('>' if strict else '>=')} {minimum}")
    return float(value)

def _boolean(value, name):
    if type(value) is not bool:
        raise ValueError(f'{name} must be a boolean')
    return value

def configure_runtime(config, device):
    """Resolve precision after seeding, with FP32 CPU and explicit CUDA policy.

    The frozen performance policy is explicit in every release configuration.
    """
    training = config['training']
    device = torch.device(device)
    enabled = _boolean(training.get('amp', True), 'training.amp') and device.type == 'cuda'
    requested = training.get('amp_dtype', 'float16')
    if requested not in ('float16', 'bfloat16', 'float32'):
        raise ValueError('training.amp_dtype must be float16, bfloat16, or float32')
    if requested == 'float32':
        enabled = False
    if enabled and requested == 'bfloat16' and (not torch.cuda.is_bf16_supported()):
        raise RuntimeError('CUDA bfloat16 was requested but this GPU does not support it')
    dtype_name = requested if enabled else 'float32'
    dtype = {'float16': torch.float16, 'bfloat16': torch.bfloat16, 'float32': torch.float32}[dtype_name]
    if 'performance' in training:
        performance = training['performance']
        if not isinstance(performance, dict):
            raise ValueError('training.performance must be an object')
        tf32 = _boolean(performance.get('tf32', True), 'training.performance.tf32')
        benchmark = _boolean(performance.get('cudnn_benchmark', False), 'training.performance.cudnn_benchmark')
        active_tf32 = tf32 and device.type == 'cuda'
        torch.set_float32_matmul_precision('high' if active_tf32 else 'highest')
        torch.backends.cuda.matmul.allow_tf32 = active_tf32
        torch.backends.cudnn.allow_tf32 = active_tf32
        torch.backends.cudnn.benchmark = benchmark and device.type == 'cuda'
        torch.backends.cudnn.deterministic = True
    elif device.type == 'cpu':
        torch.set_float32_matmul_precision('highest')
    return {'amp_enabled': enabled, 'amp_dtype': dtype, 'amp_dtype_name': dtype_name, 'grad_scaler_enabled': enabled and dtype == torch.float16, 'matmul_precision': torch.get_float32_matmul_precision(), 'cuda_matmul_tf32': torch.backends.cuda.matmul.allow_tf32, 'cudnn_tf32': torch.backends.cudnn.allow_tf32, 'cudnn_benchmark': torch.backends.cudnn.benchmark, 'cudnn_deterministic': torch.backends.cudnn.deterministic}

def build_optimizer(config, model, device):
    """AdamW with one shared LR, exempting biases and vector/scalar parameters.

    All release configurations use decay/exempt groups and the shared CUDA policy.
    """
    training = config['training']
    lr = _finite_number(training['lr'], 'training.lr', strict=True)
    decay = _finite_number(training['weight_decay'], 'training.weight_decay')
    parameters = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
    if not parameters:
        raise ValueError('Model has no trainable parameters')
    performance = training['performance']
    if not isinstance(performance, dict):
        raise ValueError('training.performance must be an object')
    fused = _boolean(performance.get('fused_optimizer', True), 'training.performance.fused_optimizer') and torch.device(device).type == 'cuda'
    decayed, exempt = ([], [])
    for name, parameter in parameters:
        (exempt if parameter.ndim <= 1 or name.rsplit('.', 1)[-1] == 'bias' else decayed).append(parameter)
    groups = []
    if decayed:
        groups.append({'params': decayed, 'weight_decay': decay})
    if exempt:
        groups.append({'params': exempt, 'weight_decay': 0.0})
    return torch.optim.AdamW(groups, lr=lr, weight_decay=decay, fused=fused)

class WarmupPlateauScheduler:
    """Five-step default warmup followed by validation-IoU plateau reductions.

    Call ``step(score)`` only after an epoch with a successful optimizer update.
    Warmup uses the base LR divided by its length on the first epoch. The last
    warmup epoch uses the full LR and establishes the first plateau reference.
    """
    VERSION = 1

    def __init__(self, optimizer, options=None):
        options = {} if options is None else options
        if not isinstance(options, dict):
            raise ValueError('training.scheduler must be an object')
        if options.get('name', 'warmup_plateau') != 'warmup_plateau':
            raise ValueError('Unsupported scheduler; expected warmup_plateau')
        integers = {}
        for name, default in (('warmup_epochs', 5), ('patience', 8), ('cooldown', 1)):
            value = options.get(name, default)
            if type(value) is not int or value < 0:
                raise ValueError(f'scheduler.{name} must be a nonnegative integer')
            integers[name] = value
        factor = _finite_number(options.get('factor', 0.5), 'scheduler.factor', strict=True)
        if factor >= 1.0:
            raise ValueError('scheduler.factor must be below 1')
        self.options = {**integers, 'factor': factor, 'threshold': _finite_number(options.get('threshold', 0.0001), 'scheduler.threshold'), 'min_lr': _finite_number(options.get('min_lr', 1e-06), 'scheduler.min_lr')}
        self.optimizer = optimizer
        self.base_lrs = [float(group['lr']) for group in optimizer.param_groups]
        if not self.base_lrs or any((not math.isfinite(lr) or lr <= 0 for lr in self.base_lrs)):
            raise ValueError('Optimizer learning rates must be finite and positive')
        if any((self.options['min_lr'] > lr for lr in self.base_lrs)):
            raise ValueError('scheduler.min_lr cannot exceed a base learning rate')
        self.completed_epochs = 0
        self.plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=self.options['factor'], patience=self.options['patience'], cooldown=self.options['cooldown'], threshold=self.options['threshold'], threshold_mode='abs', min_lr=self.options['min_lr'])
        if self.options['warmup_epochs']:
            self._set_lrs([lr / self.options['warmup_epochs'] for lr in self.base_lrs])

    def _set_lrs(self, values):
        for group, value in zip(self.optimizer.param_groups, values):
            group['lr'] = value

    def get_last_lr(self):
        return [float(group['lr']) for group in self.optimizer.param_groups]

    def step(self, score):
        score = float(score)
        if not math.isfinite(score):
            raise ValueError('Plateau score must be finite')
        self.completed_epochs += 1
        warmup = self.options['warmup_epochs']
        if self.completed_epochs < warmup:
            scale = (self.completed_epochs + 1) / warmup
            self._set_lrs([lr * scale for lr in self.base_lrs])
        else:
            self.plateau.step(score)

    def state_dict(self):
        return {'version': self.VERSION, 'options': copy.deepcopy(self.options), 'base_lrs': list(self.base_lrs), 'completed_epochs': self.completed_epochs, 'last_epoch': self.completed_epochs, 'last_lrs': self.get_last_lr(), 'plateau': copy.deepcopy(self.plateau.state_dict())}

    def load_state_dict(self, state):
        if state.get('version') != self.VERSION or state.get('options') != self.options:
            raise ValueError('Scheduler state/version does not match this warmup/plateau policy')
        completed = state.get('completed_epochs')
        if type(completed) is not int or completed < 0 or state.get('last_epoch') != completed:
            raise ValueError('Invalid completed scheduler epoch count')
        base_lrs, last_lrs = (state.get('base_lrs', []), state.get('last_lrs', []))
        count = len(self.optimizer.param_groups)
        if len(base_lrs) != count or len(last_lrs) != count:
            raise ValueError('Scheduler parameter-group count differs from the optimizer')
        for value in base_lrs:
            _finite_number(value, 'scheduler base_lr', strict=True)
        for value in last_lrs:
            _finite_number(value, 'scheduler last_lr')
        self.base_lrs, self.completed_epochs = (list(base_lrs), completed)
        self.plateau.load_state_dict(copy.deepcopy(state['plateau']))
        self._set_lrs(last_lrs)

def build_scheduler(config, optimizer):
    """Build the single frozen warmup/plateau policy."""
    return WarmupPlateauScheduler(optimizer, config['training']['scheduler'])
