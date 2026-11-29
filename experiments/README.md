**这里存放着我的passion，赠自己**

-1.本地下载

cd /home/ubuntu

git clone https://github.com/Milander001/isaaclab-learning.git

-2. 用已有 Isaac Lab 环境运行

source /home/ubuntu/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
cd /home/ubuntu/IsaacLab

./isaaclab.sh -p /home/ubuntu/isaaclab-learning/experiments/buoyancy_lab/run_buoyancy.py \
  --case all \
  --duration 2 \
  --headless

  
这四行依次是：启用 Conda、切换到你之前用过的环境、进入 Isaac Lab 目录、运行浮力实验。它不会训练神经网络，只是让四个方块模拟运动两秒并保存数据。
