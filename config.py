CONFIGS = {
    "CartPole-v1": dict(
        gamma=0.99, lr=1e-3, batch_size=64, memory_size=50_000,
        eps_start=1.0, eps_end=0.01, eps_decay=0.995,
        target_update=500, episodes=1000,
    ),
    "Acrobot-v1": dict(
        gamma=0.99, lr=1e-3, batch_size=64, memory_size=50_000,
        eps_start=1.0, eps_end=0.01, eps_decay=0.995,
        target_update=500, episodes=500,
    ),
    "MountainCar-v0": dict(
        gamma=0.99, lr=1e-3, batch_size=64, memory_size=100_000,
        eps_start=1.0, eps_end=0.01, eps_decay=0.998,  # slower decay to explore longer
        target_update=500, episodes=1500,
        shaping=True, shaping_scale=10.0,
    ),
}