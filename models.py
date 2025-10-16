import jax
import brainpy as bp
import brainpy.math as bm

import numpy as np
from tqdm import trange


class HD_cell_L1(bp.DynamicalSystem):
    def __init__(
        self,
        num: int,
        noise_strength: float = 0.01,
        tau: float = 1.0,
        tau_v: float = 10.0,
        k: float = 1.0,
        mbar: float = 15.0,
        a: float = 0.4,
        A: float = 3.0,
        J0: float = 4.0,
        z_min: float = -bm.pi,
        z_max: float = bm.pi,
        goal_a: float = 0.5,
        goal_A: float = 1.0,
        topdown: bool = False,
    ):
        super(HD_cell_L1, self).__init__()

        self.tau = tau
        self.tau_v = tau_v
        self.k = k / num * 20  # Degree of the rescaled inhibition
        self.a = a  # Half-width of the range of excitatory connections
        self.A = A  # Magnitude of the external input
        self.J0 = J0 / num * 20  # maximum connection value
        self.m = mbar * tau / tau_v
        self.noise_strength = noise_strength

        self.num = num
        self.z_min = z_min
        self.z_max = z_max
        self.z_range = z_max - z_min
        x1 = bm.linspace(z_min, z_max, num + 1)
        self.x = x1[0:-1]

        self.topdown = topdown
        self.goal_a = goal_a
        self.goal_A = goal_A

        conn_mat = self.make_conn()
        self.conn_fft = bm.fft.fft(conn_mat)

        self.r = bm.Variable(bm.zeros(num))
        self.u = bm.Variable(bm.zeros(num)) 
        self.v = bm.Variable(bm.zeros(num))
        self.input = bm.Variable(bm.zeros(num))
        self.center = bm.Variable(bm.zeros(1))
        self.centerI = bm.Variable(bm.zeros(1))
        self.total_input = bm.Variable(bm.zeros(num))

        self.integral = bp.odeint(method="exp_euler", f=self.derivative)

    def topdown_input(self, td_mod: float):
        assert bm.size(self.goal_dir) == 1

        d = self.dist(bm.asarray(self.goal_dir) - self.x)
        input_ = self.goal_A * bm.exp(-0.25 * bm.square(d / self.goal_a))

        input_ = input_ * td_mod

        return input_

    def dist(self, d):
        d = self.circle_period(d)
        d = bm.where(d > 0.5 * self.z_range, d - self.z_range, d)
        return d

    def make_conn(self):
        d = self.dist(bm.abs(self.x[0] - self.x))
        Jxx = self.J0 * bm.exp(-0.5 * bm.square(d / self.a)) / (2 * bm.pi * self.a ** 2)
        return Jxx

    def get_center(self, r, x):
        exppos = bm.exp(1j * x)
        center = bm.angle(bm.sum(exppos * r))
        return center.reshape(-1,)

    @property
    def derivative(self):
        du = lambda u, t, input: (-u + input - self.v) / self.tau
        dv = lambda v, t: (-v + self.m * self.u) / self.tau_v
        return bp.JointEq([du, dv])

    def circle_period(self, A):
        B = bm.where(A > bm.pi, A - 2 * bm.pi, A)
        B = bm.where(B < -bm.pi, B + 2 * bm.pi, B)
        return B

    def input_HD(self, HD):
        return self.A * bm.exp(-0.25 * bm.square(self.dist(self.x - HD) / self.a))

    def reset_state(self, HD_truth):
        self.r.value = bm.Variable(bm.zeros(self.num))
        self.u.value = bm.Variable(bm.zeros(self.num))
        self.v.value = bm.Variable(bm.zeros(self.num))
        self.center.value = bm.Variable(bm.zeros(1,) + HD_truth)

    def update(self, HD, ThetaInput, Topdown_mod, Dir2Goal):
        
        self.goal_dir = Dir2Goal
        self.center = self.get_center(r=self.r, x=self.x)
        Iext = self.input_HD(HD)
        
        if self.topdown: #top down control
            self.td_input = self.topdown_input(Topdown_mod)
            # self.total_input = Iext + ThetaInput * self.td_input
            self.total_input = ThetaInput * Iext + self.td_input
        else:
            self.total_input = ThetaInput * Iext
        
        # Calculate input
        r_fft = bm.fft.fft(self.r)
        Irec = bm.real(bm.fft.ifft(r_fft * self.conn_fft))
        input_total = self.total_input + Irec + bm.random.randn(self.num) * self.noise_strength
        
        # Update neural state
        u, v = self.integral(self.u, self.v, bp.share.load("t"), input_total, bm.dt)
        
        self.u.value = bm.where(u > 0, u, 0)
        self.v.value = v
        r1 = bm.square(self.u)
        r2 = 1.0 + self.k * bm.sum(r1)
        self.r.value = r1 / r2
        

class PC_cell_L2(bp.DynamicalSystem):
    def __init__(
        self,
        num=100,
        noise_strength=0.,
        tau=10.0,
        tau_v=100.0,
        mbar=75.0,
        a=0.5,
        A=1.0,
        td_A=1.0,
        J0=5.0,
        k=1,
        g = 1000,
        x_min=-bm.pi,
        x_max=bm.pi,
        num_hd = 100,
        phase_offset = 1/9,
    ):
        super(PC_cell_L2, self).__init__()

        # dynamics parameters
        self.tau = tau  # The synaptic time constant
        self.tau_v = tau_v  # The time constant of the adaptation variable
        self.num_x = num  # number of excitatory neurons for x dimension
        self.num_y = num  # number of excitatory neurons for y dimension
        self.num = self.num_x * self.num_y
        self.num_hd = num_hd
        self.k = k  # Degree of the rescaled inhibition
        self.a = a  # Half-width of the range of excitatory connections
        self.A = A  # Magnitude of the external input
        self.td_A = td_A # Magnitude of the topdown input
        self.g = g
        self.J0 = J0/g  # maximum connection value
        self.m = mbar * tau / tau_v
        self.noise_strength = noise_strength
        self.phase_offset = phase_offset

        # feature space
        self.x_range = x_max - x_min
        phi_x = bm.linspace(x_min, x_max, self.num_x + 1)  # The encoded feature values
        self.x = phi_x[0:-1]
        self.y_range = self.x_range
        phi_y = bm.linspace(x_min, x_max, self.num_y + 1)  # The encoded feature values
        self.y = phi_y[0:-1]
        x_grid, y_grid = bm.meshgrid(self.x, self.y)
        self.x_grid = x_grid.flatten()
        self.y_grid = y_grid.flatten()
        self.value_grid = bm.stack([self.x_grid, self.y_grid]).T

        # initialize conn matrix
        self.conn_mat = self.make_conn()
        
        # initialize dynamical variables
        self.r = bm.Variable(bm.zeros(self.num))
        self.u = bm.Variable(bm.zeros(self.num))
        self.v = bm.Variable(bm.zeros(self.num))
        self.input = bm.Variable(bm.zeros(self.num))
        self.center_I = bm.Variable(bm.zeros(2))
        self.center_bump = bm.Variable(bm.zeros(2))

        # 定义积分器
        self.integral = bp.odeint(method="exp_euler", f=self.derivative)

    def circle_period(self, d):
        d = bm.where(d > bm.pi, d - 2 * bm.pi, d)
        d = bm.where(d < -bm.pi, d + 2 * bm.pi, d)
        return d

    def dist(self, d):
        dis = self.circle_period(d)
        delta_x = dis[:, 0]
        delta_y = dis[:, 1]
        dis = bm.sqrt(delta_x ** 2 + delta_y ** 2)
        return dis

    def make_conn(self):
        @jax.vmap
        def get_J(v):
            d = self.dist(v - self.value_grid)
            Jxx = (
                self.J0
                * bm.exp(-0.5 * bm.square(d / self.a))
                / (bm.sqrt(2 * bm.pi) * self.a)
            )
            return Jxx

        return get_J(self.value_grid)

    def Postophase(self, pos):
        phase = pos + bm.pi  # 坐标变换
        phase_x = bm.mod(phase[0], 2 * bm.pi) - bm.pi
        phase_y = bm.mod(phase[1], 2 * bm.pi) - bm.pi
        Phase = bm.array([phase_x, phase_y])
        return Phase
    

    def input_by_conjG(self, Animal_location, HD_activity, ThetaModulator, HD_truth):
        assert bm.size(Animal_location) == 2
        num_hd = self.num_hd
        hd = bm.linspace(-bm.pi,bm.pi,num_hd) 
        # each head-direction cell corresponds to a group of Conjunctive grid cells, which in turn projects to pure grid cells with assymetric connections determined by offset(hd)
        lagvec = -bm.array([bm.cos(HD_truth), bm.sin(HD_truth)]) * self.phase_offset * 0.3 #1.4
        offset = bm.array([bm.cos(hd), bm.sin(hd)]) * self.phase_offset + 1.*lagvec.reshape(-1,1)
        self.center_conjG = self.Postophase(
            Animal_location.reshape([-1,1]) + offset.reshape(-1,num_hd)
        )  # Ideal phase using mapping function
        input = bm.zeros([num_hd, self.num])
        for i in range(num_hd):
            d = self.dist(bm.asarray(self.center_conjG[:,i]) - self.value_grid)
            input[i] = self.td_A * bm.exp(-0.25 * bm.square(d / self.a))
            
        max_hd = bm.max(HD_activity)
        hd_weight = bm.where(HD_activity>0.99*max_hd, HD_activity, 0)
        hd_weight = hd_weight/bm.sum(hd_weight)

        topdown_input = bm.matmul(input.transpose(), hd_weight).reshape(-1,) * ThetaModulator
        
        #add animal location as a sensory inout which do not receive theta modulation
        loc_ = self.Postophase(Animal_location)
        d = self.dist(bm.asarray(loc_) - self.value_grid)
        loc_input = self.A * bm.exp(-0.25 * bm.square(d / self.a))
        
        total_input = topdown_input + loc_input
        
        return total_input


    def get_center(self):
        exppos_x = bm.exp(1j * self.x_grid)
        exppos_y = bm.exp(1j * self.y_grid)
        r = bm.where(self.r > bm.max(self.r) * 0.1, self.r, 0)
        
        #get the center of the activity bump
        self.center_bump[0] = bm.angle(bm.sum(exppos_x * r))
        self.center_bump[1] = bm.angle(bm.sum(exppos_y * r))
        
        #get the center of the middle layer input (offset input)
        self.center_I[0] = bm.angle(bm.sum(exppos_x * self.input))
        self.center_I[1] = bm.angle(bm.sum(exppos_y * self.input))


    @property
    def derivative(self):
        du = (
            lambda u, t, Irec: (
                -u
                + Irec
                + self.input
                - self.v
            )
            / self.tau
        )
        dv = lambda v, t: (-v + self.m * self.u) / self.tau_v
        return bp.JointEq([du, dv])

    def reset_state(self):
        self.r.value = bm.Variable(bm.zeros(self.num))
        self.u.value = bm.Variable(bm.zeros(self.num))
        self.v.value = bm.Variable(bm.zeros(self.num))
        self.input.value = bm.Variable(bm.zeros(self.num))

    def update(self, Animal_location, HD_activity, ThetaModulator, HD_truth):
        #update the center and store them
        self.get_center()
        
        #
        input_conjG = self.input_by_conjG(Animal_location, HD_activity, ThetaModulator, HD_truth)
        
        self.input = input_conjG
        
        Irec = bm.matmul(self.conn_mat, self.r) + self.noise_strength * bm.random.randn(
            (self.num)
        )
        # Update neural state
        u, v = self.integral(self.u, self.v, bp.share["t"], Irec, bm.dt)
        self.u.value = bm.where(u > 0, u, 0)
        self.v.value = v
        r1 = bm.square(self.u)
        r2 = 1.0 + self.k * bm.sum(r1)
        self.r.value = self.g*r1 / r2
        
        
def simulate_model(
    # behavioural data
    loc_seq: np.ndarray, 
    hd_seq: np.ndarray, 
    md_seq: np.ndarray,
    gd_seq: np.ndarray,
    speed_seq: np.ndarray,
    # hd network parameters
    num_hd: int = 100, 
    tau_hd: float = 10.0, 
    tau_v_hd: float = 100.0, 
    k_hd: float = 1.0, 
    mbar_hd: float = 10.0, # hd adaptation strength
    a_hd: float = 0.4,
    A_hd: float = 3.0,
    J0_hd: float = 4.0,
    goal_a: float = 0.4, 
    goal_A: float = 3.0, 
    td: bool = True, 
    # pc network parameters
    num_pc: int = 50, 
    tau_pc: float = 10.0, 
    tau_v_pc: float = 100.0,
    k_pc: float = 1.0, 
    mbar_pc: float = 1.0, # pc adaptation strength
    a_pc: float = 0.5, 
    A_pc: float = 5.0,
    td_A: float = 5.0, 
    J0_pc: float = 10.0,
    g_pc: float = 1000.0, 
    noise_strength: float = 0.0, 
    phase_offset: float = 1.5, 
    theta_mod_hd: float = 0.4, 
    theta_mod_pc: float = 0.8, 
    td_mod: float = 4.0, 
    device: str = "cpu", 
    dt: float = 1.0, # ms
    simulation_time: int = 50000, 
):
    bm.set_platform(device)
    bm.set_dt(dt)
    bm.clear_buffer_memory(platform=device)
    
    v0 = 1.0 * bm.pi / 1000 # baseline streength
    
    # construct model
    hd_network = HD_cell_L1(
        num=num_hd, 
        noise_strength=noise_strength, 
        tau=tau_hd, 
        tau_v=tau_v_hd, 
        k=k_hd,
        mbar=mbar_hd,
        a=a_hd, 
        A=A_hd, 
        J0=J0_hd,
        z_min=-bm.pi, 
        z_max=bm.pi,
        goal_a=goal_a, 
        goal_A=goal_A,
        topdown=td, 
    )
    
    pc_network = PC_cell_L2(
        num=num_pc, 
        noise_strength=noise_strength, 
        tau=tau_pc, 
        tau_v=tau_v_pc, 
        k=k_pc,
        mbar=mbar_pc,
        a=a_pc, 
        A=A_pc,
        td_A=td_A, 
        J0=J0_pc,
        g=g_pc,
        x_min=-bm.pi, 
        x_max=bm.pi,
        num_hd=num_hd,
        phase_offset=phase_offset, 
    )
    

    def run_coupled_net(i, loc, hd, speed, gd):
        speed_mod = (2 + speed / v0) / 5
        theta_mod_strength_hd = theta_mod_hd * speed / v0
        theta_mod_strength_pc = theta_mod_pc * speed / v0
        
        t_theta = 100 # ms (10 Hz theta oscillation)
        t = i * bm.dt
        theta_phase = bm.mod(t, t_theta) / t_theta
        
        theta_mod_hd_i = 1 + theta_mod_strength_hd * bm.cos(theta_phase * 2 * bm.pi)
        theta_mod_pc_i = (1 + theta_mod_strength_pc * bm.cos(theta_phase * 2 * bm.pi)) * speed_mod
        
        hd_network.step_run(i, hd, theta_mod_hd_i, td_mod, gd)
        hd_bump_center = hd_network.center
        hd_activity = hd_network.r
        
        pc_network.step_run(i, loc, hd_activity, theta_mod_pc_i, hd)
        pc_bump_center = pc_network.center_bump
        pc_activity = pc_network.r
        
        return (
            pc_bump_center, 
            hd_bump_center, 
            pc_activity, 
            hd_activity, 
            theta_phase, 
            theta_mod_hd, 
        )
    
    timesteps = np.arange(len(loc_seq))
    
    print("Running simulations...")
    
    @bm.jit
    def run(ts, loc, hd, speed, gd):
        return bm.for_loop(run_coupled_net, (ts, loc, hd, speed, gd))
    
    pc_activity = np.empty((len(loc_seq), num_pc, num_pc))
    hd_activity = np.empty((len(loc_seq), num_hd))
    pc_bump_center = np.empty((len(loc_seq), 2))
    hd_bump_center = np.empty((len(loc_seq), 1))
    theta_phase = np.empty((len(loc_seq), ))
    theta_rhythm = np.empty((len(loc_seq), ))
    
    for i in trange(0, len(loc_seq), simulation_time):
        (
            pc_bump_center_i, 
            hd_bump_center_i, 
            pc_activity_i, 
            hd_activity_i, 
            theta_phase_i, 
            theta_mod_hd_i, 
        ) = run(
            timesteps[i:i+simulation_time], 
            loc_seq[i:i+simulation_time], 
            md_seq[i:i+simulation_time],
            speed_seq[i:i+simulation_time],
            gd_seq[i:i+simulation_time],
        )
        
        pc_bump_center[i:i+simulation_time] = pc_bump_center_i
        hd_bump_center[i:i+simulation_time] = hd_bump_center_i
        pc_activity[i:i+simulation_time] = pc_activity_i.reshape((-1, num_pc, num_pc))
        hd_activity[i:i+simulation_time] = hd_activity_i
        theta_phase[i:i+simulation_time] = theta_phase_i
        theta_rhythm[i:i+simulation_time] = theta_mod_hd_i
        
    return (
        pc_activity, 
        hd_activity, 
        pc_bump_center, 
        hd_bump_center, 
        theta_phase, 
        theta_rhythm, 
    )
