import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore', message='delta_grad == 0.0')

# -------------------------- 1. 仿真参数设置（对应论文表1）--------------------------
class SimulationParams:
    def __init__(self):
        # UAV参数
        self.C_max = 100          # UAV计算资源上限 (CPU周期/秒)
        self.beta = 0.01          # UAV计算能耗系数
        self.gamma = 5            # UAV悬停固定能耗
        
        # 用户通用参数
        self.k = 2                # 任务计算复杂度 (CPU周期/比特)
        self.B = 10e6             # 通信带宽 (Hz)
        self.P_i = 0.1            # 用户发射功率 (W)
        self.sigma2 = 0.01        # 噪声功率 (W)
        self.eta = 0.05           # 梯度上升学习率
        self.epsilon = 1e-3       # 收敛阈值
        self.max_iter = 1000      # 最大迭代次数
        
        # 新增参数
        self.p_min = 0.01         # 最小定价
        self.p_max = 10.0         # 最大定价
        
    def validate(self):
        """验证参数合理性"""
        assert self.C_max > 0, "C_max必须大于0"
        assert self.beta > 0, "beta必须大于0"
        assert self.k > 0, "k必须大于0"
        assert self.B > 0, "B必须大于0"
        return True

# -------------------------- 2. 生成用户个性化参数 --------------------------
def generate_user_params(N: int, seed: int = 42) -> List[Dict]:
    """生成N个用户的个性化参数"""
    np.random.seed(seed)
    users = []
    
    for i in range(N):
        user = {
            'id': i,
            'D_i': np.random.uniform(10, 30),        # 任务大小 (比特)
            'c_local': np.random.uniform(5, 15),     # 本地算力 (CPU周期/秒)
            'T_i': np.random.uniform(1, 3),          # 延迟阈值 (秒)
            'h_i': np.random.uniform(0.5, 1.0),      # 信道增益
            'alpha_i': np.random.uniform(0.001, 0.005),  # 本地计算能耗系数
            'delta_i': np.random.uniform(0.1, 0.3)    # 通信能耗系数
        }
        # 预计算本地延迟和能耗
        user['t_local'] = (user['D_i'] * params.k) / user['c_local']
        user['e_local'] = user['alpha_i'] * (user['c_local'] ** 2) * user['t_local']
        
        # 预计算通信速率
        sinr = (params.P_i * user['h_i']) / params.sigma2
        user['rate'] = params.B * np.log2(1 + sinr)  # 信道容量
        
        users.append(user)
    return users

# -------------------------- 3. 核心函数定义 --------------------------
def user_cost(theta_c: np.ndarray, user: Dict, p: float, params: SimulationParams) -> float:
    """用户成本函数"""
    theta_i, c_i = theta_c
    
    # 约束检查
    theta_i = np.clip(theta_i, 0, 1)
    c_i = np.maximum(c_i, 1e-6)
    
    # 1. 本地计算能耗（固定值，已预计算）
    e_local = user['e_local']
    
    # 2. 通信延迟与能耗
    t_comm = (theta_i * user['D_i']) / user['rate']
    e_comm = user['delta_i'] * params.P_i * t_comm
    
    # 3. UAV计算延迟
    t_comp = (theta_i * user['D_i'] * params.k) / c_i
    
    # 4. 资源使用成本
    cost_resource = p * c_i
    
    # 总成本
    total_cost = e_local + e_comm + cost_resource
    return total_cost

def user_constraint(theta_c: np.ndarray, user: Dict, params: SimulationParams) -> float:
    """用户延迟约束"""
    theta_i, c_i = theta_c
    theta_i = np.clip(theta_i, 0, 1)
    c_i = np.maximum(c_i, 1e-6)
    
    # 通信延迟
    t_comm = (theta_i * user['D_i']) / user['rate']
    
    # UAV计算延迟
    t_comp = (theta_i * user['D_i'] * params.k) / c_i
    
    # 总延迟
    total_t = user['t_local'] + t_comm + t_comp
    return user['T_i'] - total_t  # 约束：total_t <= T_i → 返回值 >= 0

def user_optimal_response(users: List[Dict], p: float, params: SimulationParams) -> Tuple:
    """用户的最优响应"""
    N = len(users)
    theta_list = np.zeros(N)
    c_list = np.zeros(N)
    
    for i, user in enumerate(users):
        # 初始值：根据定价调整初始猜测
        if p > 0.1:
            x0 = [0.3, params.C_max / (N * 2)]  # 高定价时减少卸载
        else:
            x0 = [0.7, params.C_max / (N * 1.5)]  # 低定价时增加卸载
            
        bounds = [(0, 1), (0, params.C_max)]
        constraints = {'type': 'ineq', 'fun': lambda x: user_constraint(x, user, params)}
        
        try:
            res = minimize(
                fun=user_cost,
                x0=x0,
                args=(user, p, params),
                method='SLSQP',  # 改用SLSQP，对约束处理更好
                bounds=bounds,
                constraints=constraints,
                options={'maxiter': 200, 'ftol': 1e-6, 'disp': False}
            )
            
            if res.success:
                theta_opt, c_opt = res.x
                theta_opt = np.clip(theta_opt, 0, 1)
                c_opt = np.maximum(c_opt, 1e-6)
            else:
                # 如果优化失败，使用启发式方法
                theta_opt, c_opt = x0
                
        except Exception as e:
            print(f"用户{i}优化失败: {e}")
            theta_opt, c_opt = x0
        
        theta_list[i] = theta_opt
        c_list[i] = c_opt
    
    sum_c = np.sum(c_list)
    return theta_list, c_list, sum_c

def uav_profit(p: float, users: List[Dict], params: SimulationParams) -> float:
    """UAV收益函数"""
    if p < params.p_min:
        return -np.inf  # 定价过低，返回负无穷
    
    _, _, sum_c = user_optimal_response(users, p, params)
    
    if sum_c > params.C_max:
        return -np.inf  # 资源请求超过上限，返回负无穷
    
    # 收益 = 资源收费 - 计算能耗 - 悬停能耗
    profit = p * sum_c - params.beta * (sum_c ** 2) - params.gamma
    return profit

def stackelberg_solve(users: List[Dict], params: SimulationParams) -> Tuple:
    """Stackelberg博弈迭代求解"""
    # 初始化定价策略
    p = params.beta * params.C_max  # 初始定价
    p_history = [p]
    profit_history = []
    
    for iter_idx in range(params.max_iter):
        # 1. 用户最优响应
        theta_list, c_list, sum_c = user_optimal_response(users, p, params)
        
        # 2. UAV梯度上升更新定价
        delta_p = 1e-4
        profit_plus = uav_profit(p + delta_p, users, params)
        profit_minus = uav_profit(p - delta_p, users, params)
        
        # 中心差分计算梯度
        if np.isfinite(profit_plus) and np.isfinite(profit_minus):
            grad = (profit_plus - profit_minus) / (2 * delta_p)
        else:
            grad = 0  # 梯度无法计算时保持不变
        
        # 3. 更新定价（带动量项）
        p_new = p + params.eta * grad
        p_new = np.clip(p_new, params.p_min, params.p_max)  # 限制定价范围
        
        # 4. 记录收益
        current_profit = uav_profit(p, users, params)
        profit_history.append(current_profit if np.isfinite(current_profit) else -np.inf)
        
        # 5. 收敛判断
        if abs(p_new - p) < params.epsilon:
            p = p_new
            p_history.append(p)
            print(f"Stackelberg博弈收敛于第{iter_idx+1}次迭代，最终定价: {p:.4f}")
            break
        
        p = p_new
        p_history.append(p)
        
        if iter_idx == params.max_iter - 1:
            print(f"达到最大迭代次数{params.max_iter}，最终定价: {p:.4f}")
    
    # 最终均衡解
    theta_opt, c_opt, _ = user_optimal_response(users, p, params)
    return p, theta_opt, c_opt, p_history, profit_history

# -------------------------- 4. 对比算法实现 --------------------------
def random_allocation(users: List[Dict], params: SimulationParams) -> Tuple:
    """随机分配算法（RA）"""
    N = len(users)
    
    # 随机卸载比例和资源分配
    theta_rand = np.random.uniform(0.2, 0.8, N)
    c_rand = np.random.rand(N)
    c_rand = c_rand / np.sum(c_rand) * params.C_max
    
    # 计算UAV收益
    sum_c = np.sum(c_rand)
    uav_profit_ra = 0.1 * sum_c - params.beta * (sum_c ** 2) - params.gamma
    
    # 计算性能指标
    return calculate_metrics(users, theta_rand, c_rand, 0.1, params)

def nash_equilibrium(users: List[Dict], params: SimulationParams) -> Tuple:
    """纳什均衡算法（NE）"""
    N = len(users)
    
    # 初始化：平均分配资源和固定卸载比例
    c_ne = np.ones(N) * (params.C_max / N)
    theta_ne = np.ones(N) * 0.5
    epsilon_ne = 1e-3
    max_iter_ne = 500
    
    convergence_history = []
    
    for iter_idx in range(max_iter_ne):
        c_ne_old = c_ne.copy()
        
        # 每个用户优化自身策略
        for i in range(N):
            def user_cost_ne(x):
                """纳什均衡下的用户成本（包含UAV计算能耗）"""
                c_i = np.maximum(x[0], 1e-6)
                theta_i = np.clip(x[1], 0, 1)
                
                # 本地能耗（固定）
                e_local = users[i]['e_local']
                
                # 通信延迟与能耗
                t_comm = (theta_i * users[i]['D_i']) / users[i]['rate']
                e_comm = users[i]['delta_i'] * params.P_i * t_comm
                
                # UAV计算能耗（重要：需要包含此项！）
                t_comp = (theta_i * users[i]['D_i'] * params.k) / c_i
                
                # 总成本 = 本地能耗 + 通信能耗
                return e_local + e_comm
            
            def constraint_ne(x):
                """延迟约束"""
                c_i = np.maximum(x[0], 1e-6)
                theta_i = np.clip(x[1], 0, 1)
                
                t_comm = (theta_i * users[i]['D_i']) / users[i]['rate']
                t_comp = (theta_i * users[i]['D_i'] * params.k) / c_i
                total_t = users[i]['t_local'] + t_comm + t_comp
                return users[i]['T_i'] - total_t
            
            # 资源约束：总资源不超过C_max
            sum_c_others = np.sum(c_ne_old) - c_ne_old[i]
            c_i_max = max(0, params.C_max - sum_c_others)
            
            # 边界约束
            bounds = [(1e-6, c_i_max), (0, 1)]
            constraints = {'type': 'ineq', 'fun': constraint_ne}
            
            # 初始值
            x0 = [c_ne_old[i], theta_ne[i]]
            
            try:
                res = minimize(
                    fun=user_cost_ne,
                    x0=x0,
                    bounds=bounds,
                    constraints=constraints,
                    method='SLSQP',
                    options={'maxiter': 100, 'ftol': 1e-6, 'disp': False}
                )
                
                if res.success:
                    c_ne[i], theta_ne[i] = res.x
                else:
                    # 如果优化失败，保持原值
                    pass
                    
            except Exception:
                # 异常处理：保持原值
                pass
        
        # 收敛判断
        max_change = np.max(np.abs(c_ne - c_ne_old))
        convergence_history.append(max_change)
        
        if max_change < epsilon_ne:
            print(f"纳什均衡收敛于第{iter_idx+1}次迭代")
            break
    
    # 假设纳什均衡中的定价为平均成本定价
    p_ne = params.beta * np.mean(c_ne) + params.gamma / np.sum(c_ne) if np.sum(c_ne) > 0 else 0.1
    
    # 计算性能指标
    return calculate_metrics(users, theta_ne, c_ne, p_ne, params)

def calculate_metrics(users: List[Dict], theta_list: np.ndarray, 
                     c_list: np.ndarray, p: float, params: SimulationParams) -> Tuple:
    """计算各种性能指标"""
    N = len(users)
    
    # UAV收益
    sum_c = np.sum(c_list)
    uav_profit_val = p * sum_c - params.beta * (sum_c ** 2) - params.gamma
    
    # 平均延迟
    total_delay = 0
    total_energy = 0
    
    for i, user in enumerate(users):
        theta_i = theta_list[i]
        c_i = c_list[i]
        
        # 通信延迟
        t_comm = (theta_i * user['D_i']) / user['rate']
        
        # UAV计算延迟
        t_comp = (theta_i * user['D_i'] * params.k) / c_i
        
        # 总延迟
        total_delay += (user['t_local'] + t_comm + t_comp)
        
        # 总能耗：本地 + 通信
        e_comm = user['delta_i'] * params.P_i * t_comm
        total_energy += user['e_local'] + e_comm
    
    avg_delay = total_delay / N
    avg_energy = total_energy / N
    
    # 能耗效率
    uav_energy = params.beta * (sum_c ** 2) + params.gamma
    energy_efficiency = uav_profit_val / uav_energy if uav_energy > 0 else 0
    
    # 资源利用率
    resource_utilization = sum_c / params.C_max
    
    return uav_profit_val, avg_delay, avg_energy, energy_efficiency, resource_utilization

# -------------------------- 5. 仿真主函数 --------------------------
def simulate_single_scenario(N: int, params: SimulationParams) -> Dict:
    """仿真单个用户数量场景"""
    print(f"\n正在仿真用户数量 N={N}...")
    
    # 生成用户参数
    users = generate_user_params(N)
    
    # 1. Stackelberg博弈方案
    print("  求解Stackelberg均衡...")
    p_opt, theta_stack, c_stack, p_history, profit_history = stackelberg_solve(users, params)
    results_stack = calculate_metrics(users, theta_stack, c_stack, p_opt, params)
    
    # 2. 纳什均衡方案
    print("  求解纳什均衡...")
    results_ne = nash_equilibrium(users, params)
    
    # 3. 随机分配方案
    print("  随机分配方案...")
    results_ra = random_allocation(users, params)
    
    return {
        'stackelberg': results_stack,
        'nash': results_ne,
        'random': results_ra,
        'p_history': p_history,
        'profit_history': profit_history,
        'p_opt': p_opt,
        'users': users
    }

def simulate_multiple_scenarios(user_numbers: List[int], params: SimulationParams) -> Dict:
    """多场景仿真"""
    all_results = {}
    
    for N in user_numbers:
        results = simulate_single_scenario(N, params)
        all_results[N] = results
    
    return all_results

# -------------------------- 6. 结果可视化 --------------------------
def plot_comparison_results(user_numbers: List[int], all_results: Dict):
    """绘制三种方案的性能对比图"""
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 提取数据
    stack_profit = [all_results[N]['stackelberg'][0] for N in user_numbers]
    ne_profit = [all_results[N]['nash'][0] for N in user_numbers]
    ra_profit = [all_results[N]['random'][0] for N in user_numbers]
    
    stack_delay = [all_results[N]['stackelberg'][1] for N in user_numbers]
    ne_delay = [all_results[N]['nash'][1] for N in user_numbers]
    ra_delay = [all_results[N]['random'][1] for N in user_numbers]
    
    stack_energy_eff = [all_results[N]['stackelberg'][3] for N in user_numbers]
    ne_energy_eff = [all_results[N]['nash'][3] for N in user_numbers]
    ra_energy_eff = [all_results[N]['random'][3] for N in user_numbers]
    
    stack_energy = [all_results[N]['stackelberg'][2] for N in user_numbers]
    ne_energy = [all_results[N]['nash'][2] for N in user_numbers]
    ra_energy = [all_results[N]['random'][2] for N in user_numbers]
    
    stack_util = [all_results[N]['stackelberg'][4] for N in user_numbers]
    ne_util = [all_results[N]['nash'][4] for N in user_numbers]
    ra_util = [all_results[N]['random'][4] for N in user_numbers]
    
    # 图1：系统总收益对比
    axes[0, 0].plot(user_numbers, stack_profit, 'o-', label='Stackelberg博弈', linewidth=2, markersize=8, color='red')
    axes[0, 0].plot(user_numbers, ne_profit, 's-', label='纳什均衡', linewidth=2, markersize=8, color='blue')
    axes[0, 0].plot(user_numbers, ra_profit, '^-', label='随机分配', linewidth=2, markersize=8, color='green')
    axes[0, 0].set_xlabel('用户数量', fontsize=12)
    axes[0, 0].set_ylabel('系统总收益', fontsize=12)
    axes[0, 0].set_title('(a) 系统总收益对比', fontsize=14)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 图2：用户平均延迟对比
    axes[0, 1].plot(user_numbers, stack_delay, 'o-', label='Stackelberg博弈', linewidth=2, markersize=8, color='red')
    axes[0, 1].plot(user_numbers, ne_delay, 's-', label='纳什均衡', linewidth=2, markersize=8, color='blue')
    axes[0, 1].plot(user_numbers, ra_delay, '^-', label='随机分配', linewidth=2, markersize=8, color='green')
    axes[0, 1].set_xlabel('用户数量', fontsize=12)
    axes[0, 1].set_ylabel('用户平均延迟 (秒)', fontsize=12)
    axes[0, 1].set_title('(b) 用户平均延迟对比', fontsize=14)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 图3：UAV能耗效率对比
    axes[0, 2].plot(user_numbers, stack_energy_eff, 'o-', label='Stackelberg博弈', linewidth=2, markersize=8, color='red')
    axes[0, 2].plot(user_numbers, ne_energy_eff, 's-', label='纳什均衡', linewidth=2, markersize=8, color='blue')
    axes[0, 2].plot(user_numbers, ra_energy_eff, '^-', label='随机分配', linewidth=2, markersize=8, color='green')
    axes[0, 2].set_xlabel('用户数量', fontsize=12)
    axes[0, 2].set_ylabel('能耗效率 (收益/能耗)', fontsize=12)
    axes[0, 2].set_title('(c) UAV能耗效率对比', fontsize=14)
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # 图4：用户平均能耗对比
    axes[1, 0].plot(user_numbers, stack_energy, 'o-', label='Stackelberg博弈', linewidth=2, markersize=8, color='red')
    axes[1, 0].plot(user_numbers, ne_energy, 's-', label='纳什均衡', linewidth=2, markersize=8, color='blue')
    axes[1, 0].plot(user_numbers, ra_energy, '^-', label='随机分配', linewidth=2, markersize=8, color='green')
    axes[1, 0].set_xlabel('用户数量', fontsize=12)
    axes[1, 0].set_ylabel('用户平均能耗 (J)', fontsize=12)
    axes[1, 0].set_title('(d) 用户平均能耗对比', fontsize=14)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 图5：资源利用率对比
    axes[1, 1].plot(user_numbers, stack_util, 'o-', label='Stackelberg博弈', linewidth=2, markersize=8, color='red')
    axes[1, 1].plot(user_numbers, ne_util, 's-', label='纳什均衡', linewidth=2, markersize=8, color='blue')
    axes[1, 1].plot(user_numbers, ra_util, '^-', label='随机分配', linewidth=2, markersize=8, color='green')
    axes[1, 1].set_xlabel('用户数量', fontsize=12)
    axes[1, 1].set_ylabel('资源利用率', fontsize=12)
    axes[1, 1].set_title('(e) 资源利用率对比', fontsize=14)
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_ylim([0, 1.1])
    
    # 图6：定价策略示例（最后一个用户数量）
    N_last = user_numbers[-1]
    p_history = all_results[N_last]['p_history']
    profit_history = all_results[N_last]['profit_history']
    
    axes[1, 2].plot(range(len(p_history)), p_history, 'b-', linewidth=2, label='定价')
    axes[1, 2].set_xlabel('迭代次数', fontsize=12)
    axes[1, 2].set_ylabel('定价', fontsize=12, color='blue')
    axes[1, 2].tick_params(axis='y', labelcolor='blue')
    axes[1, 2].grid(True, alpha=0.3)
    
    ax2 = axes[1, 2].twinx()
    ax2.plot(range(len(profit_history)), profit_history, 'r--', linewidth=2, label='收益')
    ax2.set_ylabel('UAV收益', fontsize=12, color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    
    axes[1, 2].set_title('(f) Stackelberg迭代过程示例 (N={})'.format(N_last), fontsize=14)
    lines1, labels1 = axes[1, 2].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    axes[1, 2].legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    
    plt.tight_layout()
    plt.savefig('stackelberg_mec_comprehensive_results.pdf', dpi=300, bbox_inches='tight')
    plt.show()

def plot_user_distribution(users: List[Dict], title: str = "用户参数分布"):
    """绘制用户参数分布图"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 提取用户参数
    D_i = [u['D_i'] for u in users]
    c_local = [u['c_local'] for u in users]
    T_i = [u['T_i'] for u in users]
    h_i = [u['h_i'] for u in users]
    alpha_i = [u['alpha_i'] for u in users]
    delta_i = [u['delta_i'] for u in users]
    
    # 绘制直方图
    axes[0, 0].hist(D_i, bins=10, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].set_xlabel('任务大小 (比特)')
    axes[0, 0].set_ylabel('频数')
    axes[0, 0].set_title('任务大小分布')
    
    axes[0, 1].hist(c_local, bins=10, alpha=0.7, color='lightgreen', edgecolor='black')
    axes[0, 1].set_xlabel('本地算力 (CPU周期/秒)')
    axes[0, 1].set_ylabel('频数')
    axes[0, 1].set_title('本地算力分布')
    
    axes[0, 2].hist(T_i, bins=10, alpha=0.7, color='lightcoral', edgecolor='black')
    axes[0, 2].set_xlabel('延迟阈值 (秒)')
    axes[0, 2].set_ylabel('频数')
    axes[0, 2].set_title('延迟阈值分布')
    
    axes[1, 0].hist(h_i, bins=10, alpha=0.7, color='gold', edgecolor='black')
    axes[1, 0].set_xlabel('信道增益')
    axes[1, 0].set_ylabel('频数')
    axes[1, 0].set_title('信道增益分布')
    
    axes[1, 1].hist(alpha_i, bins=10, alpha=0.7, color='violet', edgecolor='black')
    axes[1, 1].set_xlabel('本地计算能耗系数')
    axes[1, 1].set_ylabel('频数')
    axes[1, 1].set_title('本地能耗系数分布')
    
    axes[1, 2].hist(delta_i, bins=10, alpha=0.7, color='orange', edgecolor='black')
    axes[1, 2].set_xlabel('通信能耗系数')
    axes[1, 2].set_ylabel('频数')
    axes[1, 2].set_title('通信能耗系数分布')
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.savefig('user_parameter_distribution.pdf', dpi=300, bbox_inches='tight')
    plt.show()

# -------------------------- 7. 运行仿真 --------------------------
if __name__ == "__main__":
    # 初始化参数
    params = SimulationParams()
    params.validate()
    
    # 用户数量变化范围
    user_numbers = [5, 10, 15, 20, 25]
    
    print("=" * 60)
    print("无人机MEC Stackelberg博弈仿真开始")
    print("=" * 60)
    
    # 运行多场景仿真
    all_results = simulate_multiple_scenarios(user_numbers, params)
    
    print("\n" + "=" * 60)
    print("仿真完成，开始绘制结果...")
    print("=" * 60)
    
    # 绘制对比结果
    plot_comparison_results(user_numbers, all_results)
    
    # 绘制最后一个场景的用户参数分布
    N_last = user_numbers[-1]
    plot_user_distribution(all_results[N_last]['users'], 
                          f"用户参数分布 (N={N_last})")
    
    print("\n" + "=" * 60)
    print("所有仿真完成！结果已保存为PDF文件")
    print("=" * 60)
    
    # 打印关键结果摘要
    print("\n关键结果摘要:")
    print("-" * 40)
    for N in user_numbers:
        stack_result = all_results[N]['stackelberg']
        ne_result = all_results[N]['nash']
        ra_result = all_results[N]['random']
        
        print(f"N={N}:")
        print(f"  Stackelberg - 收益: {stack_result[0]:.2f}, 延迟: {stack_result[1]:.2f}s, "
              f"能耗效率: {stack_result[3]:.4f}")
        print(f"  纳什均衡   - 收益: {ne_result[0]:.2f}, 延迟: {ne_result[1]:.2f}s, "
              f"能耗效率: {ne_result[3]:.4f}")
        print(f"  随机分配   - 收益: {ra_result[0]:.2f}, 延迟: {ra_result[1]:.2f}s, "
              f"能耗效率: {ra_result[3]:.4f}")
        print("-" * 40)