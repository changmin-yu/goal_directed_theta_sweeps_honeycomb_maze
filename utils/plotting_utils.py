from typing import Optional, Dict, Any, List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import splprep

from matplotlib.patches import Wedge
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import LineCollection


def plot_circular_histogram(
    angles: np.ndarray, 
    bins: int = 36, 
    density: bool = True, 
    offset: int = 0, 
    gaps: bool = True, 
    ax=None, 
    title: str = "", 
    fontsize: float = 12, 
    colors: Optional[Dict[str, Any]] = None, 
    smooth_window: int = 0, 
    alpha: float = 0.7, 
    show_xlabels: bool = True, 
    barcolor: Optional[str] = None, 
):
    if ax is None:
        ax = plt.gca()
    
    if colors is None:
        colors = {
            'bars': '#8B3A62',
            'edge': '#662B49',
            'grid': '#E5E5E5',
            'text': 'gray',
        }
    COLORS = colors
    if barcolor is not None:
        COLORS["bars"] = barcolor
    
    angles = (angles + np.pi) % (2*np.pi) - np.pi
    
    count, bins = np.histogram(angles, bins=bins, range=(-np.pi, np.pi))
    
    if smooth_window > 0:
        padded = np.concatenate([count[-smooth_window:], count, count[:smooth_window]])
        smoothed_counts = np.convolve(padded, np.ones(smooth_window)/smooth_window, mode='valid')
        count = smoothed_counts[smooth_window-1:-smooth_window+1]
    
    widths = np.diff(bins)
    
    if density:
        area = count / angles.size
        radius = (area / widths) ** .5
    else:
        radius = count
    
    bars = ax.bar(bins[:-1], radius, zorder=1, align='edge', width=widths, color=COLORS["bars"],
                  edgecolor="k", fill=True, linewidth=0.5, alpha=alpha)
    
    ax.set_theta_offset(offset)
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    
    ax.grid(True, linestyle='-', color=COLORS['grid'], alpha=0.5)
    
    if not density:
        max_count = max(count)
        rticks = np.linspace(0, max_count, 5)
        ax.set_rticks(rticks)
    
        rlabels = ["", "", "", "", int(max_count)]
        ax.set_yticklabels(rlabels, 
                        color=COLORS['text'],
                        fontsize=fontsize)
        ax.set_rlabel_position(22.5)
    else:
        max_density = max(radius)
        rticks = np.linspace(0, max_density, 5)
        ax.set_rticks(rticks)

        max_density = max(count) / np.sum(count)
        rlabels = ["", "", "", "", f"{max_density:.2f}"]
        ax.set_yticklabels(rlabels, 
                        color=COLORS['text'],
                        fontsize=fontsize)
        ax.set_rlabel_position(22.5)
    
    ax.tick_params(axis='x', pad=10)
    ax.tick_params(axis='y', pad=-5)
    
    if gaps:
        for bar in bars:
            bar.set_edgecolor('white')
            bar.set_linewidth(0.5)

    if show_xlabels:
        ax.set_xticks(np.linspace(0, 2*np.pi, 8, endpoint=False))
        ax.set_xticklabels(['0°', '', '', '', '180°', '', '', ''], fontsize=fontsize)
    else:
        ax.set_xticks(np.linspace(0, 2*np.pi, 8, endpoint=False))
        ax.set_xticklabels(["", "", "", "", "", "", "", ""])
    
    ax.set_title(title, fontsize=fontsize, va="bottom")
    
    ax.grid(True)  
    
    plt.tight_layout()
    
    return count


def get_tab20_colors(num_segments=12):
    cmap = plt.cm.tab20
    colors = [cmap(i % 20) for i in range(num_segments)]
    return colors


def plot_expected_theta_sweep(
    d_aggregated_theta_sweeps, 
    ax=None, 
    radius: float = 4.0, 
    alpha: float = 0.4, 
    linewidth: float = 4.0, 
    start_theta_sweep_ind: int = 0, 
    end_theta_sweep_ind: int = 12, 
    rays: bool = True, 
    plot_md: bool = False, 
    fontsize: int = 20, 
    use_smooth_trajectories: bool = True, 
    plot_scalar_bar: bool = True, 
    centre=np.array([0.0, 0.0]), 
):
    if ax is None:
        ax = plt.gca()
        
    sweep_colors = get_tab20_colors(len(d_aggregated_theta_sweeps))
    sweep_colors = sweep_colors
    
    for i, direction in enumerate(d_aggregated_theta_sweeps):
        plot_theta_sweep_trajectory(
            d_aggregated_theta_sweeps[direction][start_theta_sweep_ind:end_theta_sweep_ind], 
            target_color=sweep_colors[i], 
            ax=ax, 
            linewidth=linewidth, 
            use_smooth_line=use_smooth_trajectories,
        )
    
    if rays:
        plot_rays(center=centre, radius=radius, ax=ax, alpha=alpha)
    
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    
    bar_length = 1
    x_start = xlim[1] - (xlim[1] - xlim[0]) * 0.2
    y_pos = ylim[1] - (ylim[1] - ylim[0]) * 0.1

    if plot_scalar_bar:
        ax.plot([x_start, x_start + bar_length], [y_pos, y_pos], 
                    'k-', linewidth=2)

        ax.text(x_start + bar_length/2, y_pos + (ylim[1] - ylim[0]) * 0.02, 
                    '5 cm', ha='center', va='top', fontsize=fontsize)
    
    if plot_md:
        arrow_x = ax.get_xlim()[0] + 1
        arrow_y = (ax.get_ylim()[0] + ax.get_ylim()[1]) / 2 - 4 

        ax.annotate('M.D.', 
                    xy=(arrow_x, arrow_y),
                    xytext=(arrow_x, arrow_y + 2),
                    arrowprops=dict(facecolor='black', 
                                shrink=0,
                                width=1,
                                headwidth=8,
                                headlength=10),
                    ha='right',
                    va='center')
    
    ax.set_aspect("equal")
    ax.axis("off")


def plot_rays(
    center: np.ndarray, 
    radius: int=1, 
    num_rays: int=12, 
    alpha: float=0.5, 
    colors=None, 
    ax=None, 
    invert_yaxis: bool = False,
    plot_star: bool = False, 
    star_size: int = 100, 
):
    if ax is None:
        ax = plt.gca()
    
    
    angles = np.linspace(0, 2*np.pi, num_rays, endpoint=False)
    
    x_ends = center[0] + radius * np.cos(angles)
    y_ends = center [1] + radius * np.sin(angles)
    
    if colors is None:
        colors = get_tab20_colors(num_rays)
        if invert_yaxis:
            colors = colors[9:] + colors[:9]
        else:
            colors = colors[3:] + colors[:3]
    elif len(colors) != num_rays:
        raise ValueError(f"Number of colors ({len(colors)}) must match number of angular bins!")
    
    for x, y in zip(x_ends, y_ends):
        ax.plot([center[0], x], [center[1], y], "k-", alpha=0.2)
        
    for start, end, color in zip(angles[:-1], angles[1:], colors):
        start = np.rad2deg(start)
        end = np.rad2deg(end)
        wedge = Wedge(center, radius, start, end, fc=color, ec='black', alpha=alpha)
        ax.add_artist(wedge)
    # last bin
    start = np.rad2deg(angles[-1])
    end = np.rad2deg(angles[0])
    wedge = Wedge(center, radius, start, end, fc=colors[-1], ec="black", alpha=alpha)
    ax.add_artist(wedge)
    
    ax.plot(
        center[0], 
        center[1], 
        marker="^", 
        color="gray", 
        markersize=20, 
        markeredgecolor="black",
        markeredgewidth=1.0, 
    )
    
    if plot_star:
        wedge_center_angles = []
        
        for i in range(len(angles) - 1):
            center_angle = (angles[i] + angles[i + 1]) / 2
            wedge_center_angles.append(center_angle)
        
        last_center_angle = (angles[-1] + angles[0] + 2*np.pi) / 2
        if last_center_angle > 2*np.pi:
            last_center_angle -= 2*np.pi
        wedge_center_angles.append(last_center_angle)
        
        star_radius = radius * 1.15 
        
        for center_angle, color in zip(wedge_center_angles, colors):
            star_x = center[0] + star_radius * np.cos(center_angle)
            star_y = center[1] + star_radius * np.sin(center_angle)
            ax.text(
                star_x, star_y, "G", color=color, ha="center", va="center",
                fontsize=star_size / 10, fontweight="bold"
            )
    
    return ax


def plot_theta_sweep_trajectory(
    locs: np.ndarray,
    target_color: str = "", 
    cmap: Optional[str] = None, 
    ax=None,
    linewidth: float = 2,
    smoothing: str = 'spline',
    interpolation_factor: int = 50,  # Increase for smoother curves
    gaussian_sigma: float = 1.0,
    edge_width: float = 3.5,
    highlight_start_end_inds: Optional[List[int]] = None, 
    highlight_color: str = '#4D4D4D',
    highlight_alpha: float = 0.3,
    use_smooth_line: bool = True,
    truncation: Optional[Tuple[float, float]] = None,
    show_arrow: bool = False, 
    arrow_size: float = 0.3, 
):
    if ax is None:
        ax = plt.gca()
        
    if len(locs) < 2:
        return
        
    original_length = len(locs)
        
    if smoothing == 'spline' and len(locs) >= 4:
        from scipy.interpolate import splprep, splev
        tck, u = robust_spline_interpolation(
            trajectory=locs, 
            sigma=gaussian_sigma,
            min_distance=0.01,
            s=0
        )
        u_new = np.linspace(0, 1, len(locs) * interpolation_factor)
        smooth_coords = splev(u_new, tck)
        locs = np.column_stack(smooth_coords)
        if truncation is not None:
            start_ind = int(truncation[0] * len(locs))
            end_ind = int(truncation[1] * len(locs))
            locs = locs[start_ind:end_ind]
        
    elif smoothing == 'gaussian':
        x_smooth = gaussian_filter1d(locs[:, 0], sigma=gaussian_sigma)
        y_smooth = gaussian_filter1d(locs[:, 1], sigma=gaussian_sigma)
        
        t = np.linspace(0, len(locs)-1, len(locs)*interpolation_factor)
        x_interp = np.interp(t, np.arange(len(locs)), x_smooth)
        y_interp = np.interp(t, np.arange(len(locs)), y_smooth)
        
        locs = np.column_stack([x_interp, y_interp])
    
    if cmap is not None:
        custom_cmap = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
    else:
        custom_cmap = create_custom_trajectory_cmap(target_color)
    
    if use_smooth_line:
        time_values = np.linspace(0, 1, len(locs))
        colors = custom_cmap(time_values)

        ax.plot(locs[:, 0], locs[:, 1], color='black', linewidth=edge_width, 
                solid_capstyle='round', solid_joinstyle='round', zorder=2)
        
        n_segments = min(100, len(locs)//5)
        if n_segments < 2:
            n_segments = len(locs) - 1
            
        segment_indices = np.linspace(0, len(locs)-1, n_segments+1).astype(int)
        
        for i in range(len(segment_indices)-1):
            start_idx = segment_indices[i]
            end_idx = segment_indices[i+1]
            
            segment_locs = locs[start_idx:end_idx+1]
            
            color_idx = (start_idx + end_idx) // 2
            color_value = time_values[color_idx]
            color = custom_cmap(color_value)
            
            ax.plot(segment_locs[:, 0], segment_locs[:, 1], 
                   color=color, linewidth=linewidth,
                   solid_capstyle='round', solid_joinstyle='round', zorder=3)
            
        if show_arrow and len(locs) >= 2:
            if len(locs) >= 5:
                direction_vec = locs[-1] - locs[-100*5]
            if len(locs) >= 3:
                direction_vec = locs[-1] - locs[-30*5]
            else:
                direction_vec = locs[-1] - locs[-20*5]
            
            direction_length = np.linalg.norm(direction_vec)
            if direction_length > 0:
                direction_unit = direction_vec / direction_length
                arrow_color = target_color
                
                data_range = np.max(locs, axis=0) - np.min(locs, axis=0)
                arrow_length = arrow_size * np.mean(data_range) * 0.1  # Adjust scaling factor as needed
                
                arrow_start = locs[-1]
                arrow_end = arrow_start + direction_unit * arrow_length * 3
                
                ax.annotate('', 
                        xy=arrow_end,
                        xytext=arrow_start,
                        arrowprops=dict(
                            arrowstyle='->',
                            color=arrow_color,
                            lw=linewidth * 0.8,
                            shrinkA=0,
                            shrinkB=0,
                        ),
                        zorder=4)
        
        return None
        
    else:
        locs_reshaped = locs.reshape(-1, 1, 2)
        segments = np.concatenate([locs_reshaped[:-1], locs_reshaped[1:]], axis=1)
        
        if smoothing:
            time_values = np.linspace(0, original_length-1, len(segments))
            norm = plt.Normalize(0, original_length-1)
        else:
            time_values = np.arange(len(segments))
            norm = plt.Normalize(0, len(segments))
        
        lc_edge = LineCollection(segments, colors='black', linewidth=edge_width, zorder=2)
        ax.add_collection(lc_edge)
        
        lc_color = LineCollection(segments, cmap=custom_cmap, norm=norm, zorder=3)
        lc_color.set_array(time_values)
        lc_color.set_linewidth(linewidth)
        
        ax.add_collection(lc_color)
        
        if show_arrow and len(locs) >= 2:
            direction_vec = locs[-1] - locs[-5]
            
            direction_length = np.linalg.norm(direction_vec)
            if direction_length > 0:
                direction_unit = direction_vec / direction_length
                arrow_color = target_color
                
                data_range = np.max(locs, axis=0) - np.min(locs, axis=0)
                arrow_length = arrow_size * np.mean(data_range) * 0.1
                
                arrow_start = locs[-1]
                arrow_end = arrow_start + direction_unit * arrow_length * 1
                
                ax.annotate('', 
                        xy=arrow_end,
                        xytext=arrow_start,
                        arrowprops=dict(
                            arrowstyle='->',
                            color=arrow_color,
                            lw=linewidth * 0.8,
                            shrinkA=0,
                            shrinkB=0,
                        ),
                        zorder=4)
        
        return lc_color
    
    
def create_custom_trajectory_cmap(target_color):
    return LinearSegmentedColormap.from_list('custom_cmap', 
                                           ['white', target_color])
    
    
def robust_spline_interpolation(trajectory, sigma=0.3, min_distance=0.0001, s=0):
    smoothed_trajectory = gaussian_filter1d(trajectory, sigma=sigma, axis=0)
    
    keep_indices = [0]
    for i in range(1, len(smoothed_trajectory)):
        distance = np.sqrt(np.sum((smoothed_trajectory[i] - smoothed_trajectory[keep_indices[-1]])**2))
        if distance > min_distance:
            keep_indices.append(i)
    
    if keep_indices[-1] != len(smoothed_trajectory) - 1:
        last_distance = np.sqrt(np.sum((smoothed_trajectory[-1] - smoothed_trajectory[keep_indices[-1]])**2))
        if last_distance > min_distance * 0.5:
            keep_indices.append(len(smoothed_trajectory) - 1)
    
    filtered_trajectory = smoothed_trajectory[keep_indices]
    
    if len(filtered_trajectory) < 4:
        print(f"Warning: Only {len(filtered_trajectory)} unique points, cannot fit cubic spline")
        return None, None
    
    try:
        k_degree = min(3, len(filtered_trajectory) - 1)
        
        tck, u = splprep([filtered_trajectory[:, 0], filtered_trajectory[:, 1]], 
                         s=s, k=k_degree)
        return tck, u
        
    except ValueError as e:
        print(f"Spline fitting failed: {e}")
        return None, None