import wandb
from train import train

run = wandb.init()
train(wandb.config.env, wandb.config.algo == "DDQN")