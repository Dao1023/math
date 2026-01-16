import numpy as np
import matplotlib.pyplot as plt

# 1. 定义ODE和精确解
def f(t, y):
    """ODE: dy/dt = -10y"""
    return -10 * y

def exact_solution(t):
    """精确解: y(t) = e^(-10t)"""
    return np.exp(-10 * t)

# 2. 显式欧拉法函数
def explicit_euler(f, y0, t0, tn, dt):
    """
    使用显式欧拉法求解ODE
    f: 导数函数
    y0: 初始值
    t0: 初始时间
    tn: 结束时间
    dt: 时间步长
    """
    t_values = [t0]
    y_values = [y0]
    t = t0
    y = y0

    while t < tn:
        # 如果下一步会超过tn，则调整dt
        if t + dt > tn:
            dt = tn - t

        y_next = y + dt * f(t, y)
        t_next = t + dt

        t_values.append(t_next)
        y_values.append(y_next)

        t = t_next
        y = y_next
    return np.array(t_values), np.array(y_values)

# 3. 设置模拟参数
y0 = 1.0  # 初始条件 y(0) = 1
t0 = 0.0  # 初始时间
tn = 1.0  # 结束时间

# 不同时间步长 (dt) 的列表
# 这里的临界步长是 dt = 2 / |-10| = 0.2
dts = [0.05,  # 稳定 (dt < 0.2)
       0.15,  # 稳定但有振荡 (dt 接近 0.2)
       0.25,  # 发散 (dt > 0.2)
       0.35]  # 更快发散

# 4. 绘图
plt.figure(figsize=(10, 6))

# 绘制精确解
t_exact = np.linspace(t0, tn, 500)
plt.plot(t_exact, exact_solution(t_exact), 'k--', linewidth=2, label='Exact Solution $e^{-10t}$')

# 绘制不同dt的显式欧拉解
for dt in dts:
    t_euler, y_euler = explicit_euler(f, y0, t0, tn, dt)
    plt.plot(t_euler, y_euler, 'o-', markersize=4, label=f'Explicit Euler ($\Delta t={dt}$)')

plt.title('Explicit Euler Method vs. Exact Solution for $dy/dt = -10y$')
plt.xlabel('Time (t)')
plt.ylabel('y(t)')
plt.legend()
plt.grid(True)
plt.ylim([-5, 5]) # 限制y轴范围以更好地观察发散
plt.axhline(0, color='gray', linestyle='--', linewidth=0.8) # 辅助线
plt.show()
