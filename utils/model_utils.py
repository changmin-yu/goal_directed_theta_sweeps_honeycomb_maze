from typing import List

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.interpolate import interp1d
from scipy.signal import find_peaks
    

def simulate_honeycomb_trajectory(
    t_max: float = 1.0, 
    dt: float = 0.01, 
    p_move: float = 0.95, 
    drift_factor: float = 0.0, 
    speed: float = 0.5, 
    rotation_speed: float = np.pi / 50,
    stick_length: float = 0.2, 
    goal_loc: List[float] = [0.0, 0.0], 
    env_size: float = 1.0, 
    min_rotation_duration: float = 0.3, 
    max_rotation_duration: float = 1.0, 
    dt_upsampled: float = 0.001, 
):
    time_steps = int(t_max / dt)
    
    # initialise position and movement direction
    pos_A = np.array([env_size / 2, env_size / 2])
    angle = 0.0
    pos_B = pos_A + stick_length * np.array([np.cos(angle), np.sin(angle)])
    move_angle = np.random.uniform(-np.pi, np.pi)
    
    A_trajectory = np.zeros((time_steps, 2))
    B_trajectory = np.zeros((time_steps, 2))
    head_directions = np.zeros(time_steps)
    rotation_phases = np.zeros(time_steps, dtype=bool)
    rotation_direction_flag = np.zeros(time_steps)
    ts_list = np.zeros(time_steps)
    
    step_count = 0
    current_time = 0.0
    just_rotated = False
    
    while step_count < time_steps:
        if (np.random.rand() < p_move and not just_rotated) or just_rotated:
            move_angle = (drift_factor * move_angle) + ((1 - drift_factor) * np.random.uniform(-np.pi, np.pi))
            step_size = speed * dt
            new_pos_A = pos_A + step_size * np.array([np.cos(move_angle), np.sin(move_angle)])
            new_pos_A = np.clip(new_pos_A, 0, env_size)
            pos_A = new_pos_A
            pos_B = pos_A + stick_length * np.array([np.cos(angle), np.sin(angle)])
            
            A_trajectory[step_count, :] = pos_A
            B_trajectory[step_count, :] = pos_B
            head_directions[step_count] = angle
            rotation_phases[step_count] = False
            rotation_direction_flag[step_count] = 0
            ts_list[step_count] = current_time
            
            step_count += 1
            current_time += dt
            just_rotated = False
        else:
            direction_flag = np.random.choice([1, -1])
            rotation_duration = int(np.random.uniform(min_rotation_duration, max_rotation_duration) / dt)
            
            for _ in range(min(rotation_duration, time_steps - step_count)):
                angle -= direction_flag * rotation_speed
                angle = (angle + np.pi) % (2 * np.pi) - np.pi
                pos_B = pos_A + stick_length * np.array([np.cos(angle), np.sin(angle)])
                
                A_trajectory[step_count, :] = (pos_A + pos_B) / 2
                B_trajectory[step_count, :] = pos_B
                head_directions[step_count] = angle
                rotation_phases[step_count] = True
                rotation_direction_flag[step_count] = direction_flag
                ts_list[step_count] = current_time
                
                step_count += 1
                current_time += dt
                if step_count >= time_steps:
                    break
            
            just_rotated = True
        
    displacement = np.linalg.norm(np.diff(B_trajectory, axis=0), axis=1)
    speeds = np.concatenate(([0], displacement / dt))
    
    time_upsampled = np.arange(0, ts_list[-1] + dt_upsampled, dt_upsampled)
    
    pos_x_A_upsampled = interp1d(ts_list, A_trajectory[:, 0], kind='linear', fill_value="extrapolate")(time_upsampled)
    pos_y_A_upsampled = interp1d(ts_list, A_trajectory[:, 1], kind='linear', fill_value="extrapolate")(time_upsampled)
    pos_x_B_upsampled = interp1d(ts_list, B_trajectory[:, 0], kind='linear', fill_value="extrapolate")(time_upsampled)
    pos_y_B_upsampled = interp1d(ts_list, B_trajectory[:, 1], kind='linear', fill_value="extrapolate")(time_upsampled)
    trajectory_A_upsampled = np.vstack((pos_x_A_upsampled, pos_y_A_upsampled)).T
    trajectory_B_upsampled = np.vstack((pos_x_B_upsampled, pos_y_B_upsampled)).T
    
    hd_upsampled = interp1d(ts_list, head_directions, kind='linear', fill_value="extrapolate")(time_upsampled)
    hd_upsampled = (hd_upsampled + np.pi) % (2 * np.pi) - np.pi
    
    speed_upsampled = interp1d(ts_list, speeds, kind='linear', fill_value="extrapolate")(time_upsampled)
    
    rotation_phase_upsampled = interp1d(ts_list, rotation_phases.astype(int), kind='nearest', fill_value="extrapolate")(time_upsampled).astype(bool)
    rotation_direction_flag_upsampled = interp1d(ts_list, rotation_direction_flag, kind='nearest', fill_value="extrapolate")(time_upsampled).astype(int)
    
    vec_to_goal = goal_loc - trajectory_B_upsampled
    goal_directions_upsampled = np.arctan2(vec_to_goal[:, 1], vec_to_goal[:, 0])
    
    velocity = np.zeros_like(trajectory_B_upsampled)
    velocity[:-1, :] = np.diff(trajectory_B_upsampled, axis=0)
    movement_directions_upsampled = np.arctan2(velocity[:, 1], velocity[:, 0])
    movement_directions_upsampled = (movement_directions_upsampled + np.pi)
    
    return (
        trajectory_A_upsampled,
        trajectory_B_upsampled,
        hd_upsampled,
        movement_directions_upsampled,
        goal_directions_upsampled,
        speed_upsampled,
        rotation_phase_upsampled,
        time_upsampled,
        velocity,
        rotation_direction_flag_upsampled
    )


def compute_spatial_tuning(
    activity: np.ndarray, 
    pos: np.ndarray, 
    cell_ind_x: int, 
    cell_ind_y: int, 
    filter_sigma: float = 0.0,
    samples_per_sec: int = 1000, 
    dim: int = 40, 
):
    activity_cell = activity[:, cell_ind_x, cell_ind_y]
    
    pos_x = (pos[:, 0] * dim).astype(int)
    pos_y = (pos[:, 1] * dim).astype(int)
    
    occupancy_map = np.zeros((dim, dim))
    rates = np.zeros((dim, dim))
    
    diff_ts = np.array([1/samples_per_sec] * len(pos))
    
    np.add.at(occupancy_map, (pos_x, pos_y), diff_ts)
    np.add.at(rates, (pos_x, pos_y), activity_cell)
    
    ratemap = np.divide(rates, occupancy_map, out=np.zeros_like(rates), where=occupancy_map!=0)
    
    if filter_sigma > 0.0:
        ratemap = gaussian_filter(ratemap, sigma=filter_sigma)
    
    return ratemap


def retrieve_sweep_stats(
    loc_seq: np.ndarray, 
    hd_seq: np.ndarray, 
    velocity_seq: np.ndarray, 
    pc_bumpcenter_seq: np.ndarray, 
    theta_phase: np.ndarray,
    goal_loc: np.ndarray, 
    theta_cycle_ts: float = 100.0, # ms
    start_ind: int = 15, 
    end_ind: int = 65, 
):
    peaks, _ = find_peaks(theta_phase)
    peaks -= int(theta_cycle_ts / 2)
    
    md_rel_gd_at_troughs = []
    bd_rel_gd = []
    bd_rel_md = []
    bd_rel_hd = []
    
    bd_rel_gd_v2 = []
    bd_rel_md_v2 = []
    bd_rel_hd_v2 = []
    
    bump_distance_rel_loc = []
    bd_rel_md_all_phase = []
    sweep_length = []
    iod_rel_gd = []
    io_distance = []
    iod_rel_md = []
    
    for i in range(len(peaks)-1):
        vec = goal_loc - loc_seq[peaks[i]]
        angle = np.arctan2(vec[1], vec[0]) - np.arctan2(velocity_seq[peaks[i], 1], velocity_seq[peaks[i], 0])
        angle = np.degrees(angle) % 360
        md_rel_gd_at_troughs.append(angle)
        
        bump_trajectory_cycle = pc_bumpcenter_seq[peaks[i]:peaks[i+1], :]
        
        io_loc = bump_trajectory_cycle[start_ind, :]
        io_vec = io_loc - loc_seq[peaks[i]+start_ind, :]
        
        io_distance_cycle = np.linalg.norm(io_vec)
        io_distance.append(io_distance_cycle)
        
        iod_rel_gd_cycle = np.arctan2(io_vec[1], io_vec[0]) - np.arctan2(vec[1], vec[0])
        iod_rel_gd_cycle = np.radians(np.degrees(iod_rel_gd_cycle) % 360)
        iod_rel_gd.append(iod_rel_gd_cycle)
        
        iod_rel_md_cycle = np.arctan2(io_vec[1], io_vec[0]) - np.arctan2(velocity_seq[peaks[i], 1], velocity_seq[peaks[i], 0])
        iod_rel_md_cycle = np.radians(np.degrees(iod_rel_md_cycle) % 360)
        iod_rel_md.append(iod_rel_md_cycle)
        
        loc_cycle = loc_seq[peaks[i]:peaks[i+1], :]
        bump_distance_rel_loc_cycle = np.linalg.norm(bump_trajectory_cycle - loc_cycle, axis=1)
        sweep_length_cycle = np.max(bump_distance_rel_loc_cycle) - np.min(bump_distance_rel_loc_cycle)
        sweep_length.append(sweep_length_cycle)
        
        bd_rel_md_seq = []
        bump_distance_seq = []
        
        vec = goal_loc - loc_cycle[start_ind, :]
        bd_vec = bump_trajectory_cycle[end_ind, :] - bump_trajectory_cycle[start_ind, :]
        bd_temp = np.arctan2(bd_vec[1], bd_vec[0]) - np.arctan2(vec[1], vec[0])
        
        bd_rel_gd_v2_temp = bd_temp - np.arctan2(vec[1], vec[0])
        bd_rel_gd_v2_temp = np.radians(np.degrees(bd_rel_gd_v2_temp) % 360)
        bd_rel_gd_v2.append(bd_rel_gd_v2_temp)
        
        bd_rel_md_v2_temp = bd_temp - np.arctan2(velocity_seq[peaks[i], 1], velocity_seq[peaks[i], 0])
        bd_rel_md_v2_temp = np.radians(np.degrees(bd_rel_md_v2_temp) % 360)
        bd_rel_md_v2.append(bd_rel_md_v2_temp)
        
        hd_vec = np.array([np.cos(hd_seq[peaks[i]]), np.sin(hd_seq[peaks[i]])])
        bd_rel_hd_v2_temp = bd_temp - np.arctan2(hd_vec[1], hd_vec[0])
        bd_rel_hd_v2_temp = np.radians(np.degrees(bd_rel_hd_v2_temp) % 360)
        bd_rel_hd_v2.append(bd_rel_hd_v2_temp)
        
        for j in range(start_ind, end_ind):
            goal_vec = goal_loc - loc_cycle[j, :]
            bump_vec = bump_trajectory_cycle[j, :] - loc_cycle[j, :]
            
            bd_rel_gd_cycle = np.arctan2(bump_vec[1], bump_vec[0]) - np.arctan2(goal_vec[1], goal_vec[0])
            bd_rel_gd_cycle = np.radians(np.degrees(bd_rel_gd_cycle) % 360)
            bd_rel_gd.append(bd_rel_gd_cycle)

            bd_rel_md_cycle = np.arctan2(bump_vec[1], bump_vec[0]) - np.arctan2(velocity_seq[peaks[i]+j, 1], velocity_seq[peaks[i]+j, 0])
            bd_rel_md_cycle = np.degrees(bd_rel_md_cycle) % 360
            bd_rel_md_seq.append(bd_rel_md_cycle)
            bd_rel_md_cycle = np.radians(bd_rel_md_cycle)
            bd_rel_md.append(bd_rel_md_cycle)

            hd_vec = np.array([np.cos(hd_seq[peaks[i]+j]), np.sin(hd_seq[peaks[i]+j])])
            bd_rel_hd_cycle = np.arctan2(bump_vec[1], bump_vec[0]) - np.arctan2(hd_vec[1], hd_vec[0])
            bd_rel_hd_cycle = np.radians(np.degrees(bd_rel_hd_cycle) % 360)
            bd_rel_hd.append(bd_rel_hd_cycle)

            bump_distance_rel_loc_temp = np.linalg.norm(bump_vec)
            bump_distance_seq.append(bump_distance_rel_loc_temp)

        bump_distance_rel_loc.append(bump_distance_seq)
        bd_rel_md_all_phase.append(bd_rel_md_seq)
        
    return (
        np.array(md_rel_gd_at_troughs), 
        np.array(bd_rel_gd), 
        np.array(bd_rel_md), 
        np.array(bd_rel_hd), 
        bump_distance_rel_loc, 
        bd_rel_md_all_phase,
        np.array(sweep_length), 
        np.array(iod_rel_gd), 
        np.array(io_distance), 
        np.array(iod_rel_md), 
        np.array(bd_rel_gd_v2), 
        np.array(bd_rel_md_v2), 
        np.array(bd_rel_hd_v2), 
    )
    
    
def compute_expected_theta_sweeps(
    md_rel_gd_at_troughs: np.ndarray,
    bd_rel_md_all_phase: List[np.ndarray], 
    bump_distance_rel_loc: List[np.ndarray],
    angle_bin: float = 30.0, 
):
    d_sweeps = {}
    for md_rel_gd, bd_rel_md, bump_dist in zip(md_rel_gd_at_troughs, bd_rel_md_all_phase, bump_distance_rel_loc):
        md_rel_gd = md_rel_gd % 360
        ind = int(md_rel_gd // angle_bin)
        
        if ind not in d_sweeps:
            d_sweeps[ind] = []
        d_sweeps[ind].append((bd_rel_md, bump_dist))
        
    d_expected_sweeps = {}
    for k in range(len(d_sweeps)):
        sweep_angle = []
        sweep_distance = []
        for bd_rel_md, bump_dist in d_sweeps[k]:
            sweep_angle.append(bd_rel_md)
            sweep_distance.append(bump_dist)

        sweep_angle = np.stack(sweep_angle)
        sweep_distance = np.stack(sweep_distance)
        
        mean_angle = np.mean(np.exp(1j * np.radians(sweep_angle)), axis=0)
        mean_angle = np.degrees(np.angle(mean_angle)) % 360
        
        mean_distance = np.mean(sweep_distance, axis=0)
        
        expected_sweep = np.zeros((len(mean_angle), 2))
        
        for i in range(len(mean_angle)):
            expected_sweep[i] = np.array([
                mean_distance[i] * np.sin(np.deg2rad(mean_angle[i])), 
                mean_distance[i] * np.cos(np.deg2rad(mean_angle[i])),
            ])
        
        d_expected_sweeps[k] = expected_sweep
    
    return d_expected_sweeps
