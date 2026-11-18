"""Exact torch-only equivalents of the five einops patterns used upstream."""


def rearrange(x, pattern, **axes):
    if pattern == 'b n (h d) -> b h n d':
        b, n, channels = x.shape
        h = axes['h']
        return x.reshape(b, n, h, channels // h).permute(0, 2, 1, 3)
    if pattern == 'b h n d -> b n (h d)':
        b, h, n, d = x.shape
        return x.permute(0, 2, 1, 3).reshape(b, n, h * d)
    if pattern == 'b c h w -> b (h w) c':
        return x.flatten(2).transpose(1, 2)
    if pattern == 'b (h w) c -> b c h w':
        b, n, channels = x.shape
        h = axes['h']
        return x.transpose(1, 2).reshape(b, channels, h, n // h)
    if pattern == 'h w b l c -> l b c h w':
        return x.permute(3, 2, 4, 0, 1)
    raise ValueError(f'Unsupported upstream tensor pattern: {pattern}')
