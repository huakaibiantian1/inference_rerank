apt install -y libibverbs-dev
apt-get install -y libgl1-mesa-glx

set -ex


source /opt/conda/bin/activate
# source activate vllm1
# pip install qwen_vl_utils
# pip install -i https://pypi.org/simple/ liger-kernel

source activate /mnt/afs/qinshenghao/miniconda3/envs/vllm1

export NNODES=${NNODES:-1}
export CODE_DIR=/mnt/afs/mazheng2/code/verl
export PYTHONPATH=$CODE_DIR:$PYTHONPATH

export VLLM_USE_V1=1
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
export VERL_PPO_LOGGING_LEVEL=DEBUG


# export NCCL_DEBUG=INFO
export NCCL_IB_TIMEOUT=200
export NCCL_IB_RETRY_CNT=20
export NCCL_IB_AR_THRESHOLD=0

echo $MASTER_ADDR 
echo $MASTER_PORT 
echo $WORLD_SIZE 
echo $RANK

export NCCL_P2P_LEVEL=NVL
export PYTHONPATH=$PWD:$PYTHONPATH
# export HF_HOME=$(realpath $PWD/../../cache/huggingface/)

export num_nodes=$WORLD_SIZE
start_time=$(date +%Y%m%d%H%M)

# num_nodes has to be at least 1
if [ $num_nodes -lt 1 ]; then
    echo "Number of nodes must be at least 1"
    exit 1
fi

# if HOST contains "master", then this is the head node
if [[ $RANK -eq 0 ]]; then
    node_role="master"
else
    node_role="worker"
fi
head_node_ip=$MASTER_ADDR


wait_time=15
if [ "$node_role" == "master" ]; then
    service ssh start
    echo "Starting Ray head node..."
    # Start Ray on this node as the head node and extract its address
    # The `ray start --head` command outputs information that includes the address,
    # but here we're assuming it's known or statically assigned for simplicity.
    ray start --head --dashboard-host 0.0.0.0 --port=6379 --dashboard-port=8265 --resources '{"COMPUTE": 100000000000000.0, "HEAD": 100000000000000.0}'
    sleep $wait_time
elif [ "$node_role" == "worker" ]; then
    sleep $wait_time
    attempt=1
    echo "Starting Ray worker node and attempting to connect to the head node at $head_node_ip:6379"
    while true; do
        # Attempt to start Ray and connect to the head node
        ray start --address="$head_node_ip:6379" --dashboard-port=8265 --resources '{"COMPUTE": 100000000000000.0, "virtual_cluster_default": 100000000000000.0}'  && break || {
            if [ $attempt -le 5 ]; then
                echo "Ray worker start attempt $attempt failed. Retrying in $wait_time seconds..."
                ((attempt++))
                sleep $wait_time
            else
                echo "Failed to connect to the head node after $wait_time attempts. Exiting."
                exit 1
            fi
        }
    done
fi
# run the training script once Ray has been started on all nodes
sleep $wait_time
if [ "$node_role" == "master" ]; then
    num_active_ray_nodes=$(ray list nodes | grep ALIVE | wc -l)
    echo "Number of active Ray nodes: $num_active_ray_nodes"
    if [ $num_active_ray_nodes -lt $num_nodes ]; then
        echo "Waiting for all Ray nodes to start..."
        attempt=1
        while true; do
            num_active_ray_nodes=$(ray list nodes | grep ALIVE | wc -l)
            if [ $num_active_ray_nodes -eq $num_nodes ]; then
                break
            elif [ $attempt -le 5 ]; then
                echo "python command attempt $attempt failed. Retrying in $wait_time seconds..."
                ((attempt++))
                sleep $wait_time
            else
                echo "Failed to connect to the head node after $wait_time attempts. Exiting."
                exit 1
            fi
        done
    fi
    echo "End starting"
    echo "Model directory: $model_dir"
    echo "Served model name: $served_model_name"
    echo "Tensor parallel size: $GPUS_PER_NODE"
    echo "Pipeline parallel size: $num_nodes"
    curr_time=$(date +%Y%m%d%H%M%S)
    # log_file="$work_dir/log_${curr_time}.log"
    # api ip is pod ip, not host ip
    vllm serve $model_dir \
    --tensor-parallel-size $GPUS_PER_NODE \
    --pipeline-parallel-size $num_nodes \
    --distributed-executor-backend ray \
    --host 0.0.0.0 \
    --port 8090 \
    --max-model-len 128000 \
    --enable-auto-tool-choice \
    --tool-call-parser glm45 \
    --reasoning-parser glm45 \
    --served-model-name $served_model_name
    # # > $log_file 2>&1
    sleep 10d
else
    sleep 10d
fi

