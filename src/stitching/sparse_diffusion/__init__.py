"""Sparse discrete diffusion model for the stitching edge prediction task.

Restricts SparseDiff to operate only on the separator <-> boundary candidate
edge set instead of the full n(n-1)/2 upper triangle. All other positions
(within-group known edges, cross-boundary forbidden positions) are held as
fixed context during the forward/reverse diffusion.
"""
