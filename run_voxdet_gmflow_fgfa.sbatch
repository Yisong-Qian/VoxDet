#!/bin/bash
#SBATCH -J voxdet_gmflow_fgfa          # 任务名
#SBATCH -o slurm_logs/voxdet_%j.out          # 标准输出日志
#SBATCH -e slurm_logs/voxdet_%j.err          # 标准错误日志
#SBATCH -p mcml-hgx-a100-80x4          # 分区，与 salloc 一致
#SBATCH --qos=mcml                     # QoS，与 salloc 一致
#SBATCH --gres=gpu:2                   # 要 2 张 GPU（与 salloc 一致）
#SBATCH -N 1                           # 1 个节点
#SBATCH --ntasks-per-node=1            # 每节点 1 个任务
#SBATCH -c 8                           # 8 个 CPU 线程（可按需调整）
#SBATCH --mem=64G                      # 64G 内存（可按需调整）
#SBATCH -t 2-00:00:00                  # 最长运行时间 2 天（与 salloc 一致）

cd /dss/dssfs05/pn39qo/pn39qo-dss-0001/di97fer/VoxDet

# 根据你自己的环境初始化
source ~/.bashrc
conda activate voxdet                  # 你的 conda 环境名

python main.py \
  --config_path configs/voxdet-semantickitti-cam-gmflow-fgfa.py \
  --log_folder voxdet-semantickitti-cam-gmflow-fgfa \
  --seed 42 \
  --log_every_n_steps 100
