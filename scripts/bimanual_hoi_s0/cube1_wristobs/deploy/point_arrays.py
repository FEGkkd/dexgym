"""The object-point part of a policy (DEXGYM_OBJECT_POINTS) as arrays of a robot package, for swap_net.py and export_bundle.py."""


def point_arrays(actor, info, data):
    """Write or remove the arrays p_* in DATA and the version in INFO: code that does not know the points must refuse such a package."""
    for key in [k for k in data if k.startswith('p_')]: del data[key]
    info.pop('object_points', None); info['schema'] = 'pose-policy-1'; net = getattr(actor, 'object_points', None)
    if net is None: return
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.object_points import architecture
    data.update(p_points=net.points.numpy(), p_enter=net.enter.weight.detach().numpy(), p_middle=net.middle.numpy(), p_scale=net.scale.numpy())
    for k, layer in enumerate((net.first, net.second, net.squeeze)): data[f'p_w{k}'], data[f'p_b{k}'] = layer.weight.detach().numpy(), layer.bias.detach().numpy()
    info.update(schema='pose-policy-2', object_points=architecture(len(net.points)) | {'columns': [c.start for c in net.columns]})
