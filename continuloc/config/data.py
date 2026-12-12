"""Shared data options for training, inference and split export."""

FILTER_ORDER_KEYS = frozenset({'filter_scale_before_edge', 'percentile_before_edge_filter'})


def resolve_filter_scale_before_edge(scale_filter_mode, filter_scale_before_edge=None, *,
                                     percentile_before_edge_filter=None):
    if filter_scale_before_edge is not None:
        if not isinstance(filter_scale_before_edge, bool):
            raise ValueError('filter_scale_before_edge must be a boolean')
        return filter_scale_before_edge
    if percentile_before_edge_filter is not None and not isinstance(percentile_before_edge_filter, bool):
        raise ValueError('percentile_before_edge_filter must be a boolean')
    return percentile_before_edge_filter is True and scale_filter_mode == 'percentile'
