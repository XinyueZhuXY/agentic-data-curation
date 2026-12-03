"""Unified-format custom rejection rule; no clipping piles values on boundaries."""
def within_bounds(rule,ns):
 return [name for name,(lo,hi) in rule['bounds'].items() if not lo<=ns['v'][name]<=hi]
