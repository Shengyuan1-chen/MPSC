import csv
import logging
import logging
import os
import pathlib
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from sklearn.preprocessing import OneHotEncoder
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

tep, \
    mAP_metric_last_timestep, MRR_metric_last_timestep, maksed_mse_loss


def train(args):
    args.save_dir = increment_path(Path(args.project) / args.name, exist_ok=args.exist_ok, sep='-')
    # os.path.exists()就是判断括号里的文件是否存在的意思，括号内的可以是文件路径。
    # os.makedirs() 方法用于递归创建目录。
    if not os.path.exists(args.save_dir): os.makedirs(args.save_dir)

    # Setup logger 设置记录器
    # [:]与[::]是通用序列操作其中的两个，用[:]或[::]对多数序列类型（可变的或不可变的）（如字符串、列表等）序列中元素进行截取
    # 例如：s[i:j] 从下标i到下标j，截取序列s中的元素；s[i:j:k] 从下标i到下标j，步数为k，截取序列s中的元素。省略或NONE会被0或者len(s)取代
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    # 日志一共分成5个等级，从低到高分别是：DEBUG ,INFO ,WARNING ,ERROR, CRITICAL。
    # DEBUG：详细的信息,通常只出现在诊断问题上
    logging.basicConfig(level=logging.DEBUG,

    logging.getLogger('matplotlib.font_manager').disabled = True

    # Save run settings 保存运行设置
    logging.info(args)
    with open(os.path.join(args.save_dir, 'args.yaml'), 'w') as f:
        yaml.dump(vars(args), f, sort_keys=False)

    # Save python code
    zipf = zipfile.ZipFile(os.path.join(args.save_dir, 'code.zip'), 'w', zipfile.ZIP_DEFLATED)
    zipdir(pathlib.Path().absolute(), zipf, include_format=['.py'])
    zipf.close()

  
    logging.info(
        f"raw_X.shape: {raw_X.shape}; "
        f"Four features: {args.feature1}, {args.feature2}, {args.feature3}, {args.feature4}, {args.feature5}.")
    logging.info(f"raw_A.shape: {raw_A.shape}; Edge from row_index to col_index with weight (frequency).")
    num_pois = raw_X.shape[0]
    # print(num_pois)

    # One-hot encoding poi categories  one-hot编码poi类别

    # shape[-1]代表最后一个维度，如在二维张量里，shape[-1]表示列数，注意，即使是一维行向量，shape[-1]表示行向量的元素总数，换言之也是列数
    num_cats = one_hot_rlt.shape[-1]
    # 构造全是0的矩阵，两个参数是行和列数
    X = np.zeros((num_pois, raw_X.shape[-1] - 1 + num_cats), dtype=np.float32)
    # X的第一列取raw_X的第一列，也就是签到次数checkin_cnt
    X[:, 0] = raw_X[:, 0]
    # X的第二列到num_cats+1列是独热编码的结果
    X[:, 1:num_cats + 1] = one_hot_rlt
    # X的最后两列是经、纬度
    X[:, num_cats + 1:] = raw_X[:, 2:]
    logging.info(f"After one hot encoding poi cat, X.shape: {X.shape}")
    logging.info(f'POI categories: {list(one_hot_encoder.categories_[0])}')
    # Save ont-hot encoder
    with open(os.path.join(args.save_dir, 'one-hot-encoder.pkl'), "wb") as f:
        pickle.dump(one_hot_encoder, f)

    # Normalization
    print('Laplacian matrix...')
    A = calculate_laplacian_matrix(raw_A, mat_type='hat_rw_normd_lap_mat')

    def load_csv(path):
        data_read = pd.read_csv(path)
        list = data_read.values.tolist()
        data = np.array(list)

    # Cat id to index
    cat_ids = list(set(nodes_df[args.feature2].tolist()))
    cat_id2idx_dict = dict(zip(cat_ids, range(len(cat_ids))))

    # Poi idx to cat idx
    poi_idx2cat_idx_dict = {}
    # 将重新编号后的poi和cat_id对应起来
    fo


                input_seq = []
                label_seq = []
                for i in range(len(poi_idxs) - 1):
                    # append将对象附加到列表的末尾
                    input_seq.append((poi_idxs[i], time_feature[i]))
                    label_seq.append((poi_idxs[i + 1], time_feature[i + 1]))
                # 条件为真，进行下一次循环。条件为假，继续此次循环。
                if len(input_seq) < args.short_traj_thres:
                    continue

                self.traj_seqs.append(traj_id)
                self.input_seqs.append(input_seq)
                self.label_seqs.append(label_seq)

        def __len__(self):
            # assert断言语句，条件为真继续执行，假报错
            assert len(self.input_seqs) == len(self.label_seqs) == len(self.traj_seqs)
            return len(self.traj_seqs)

        def __getitem__(self, index):
            return (self.traj_seqs[index], self.input_seqs[index], self.label_seqs[index])

    class TrajectoryDatasetVal(Dataset):
        def __init__(self, df):
            self.df = df
            self.traj_seqs = []
            self.input_seqs = []
            self.label_seqs = []

            for traj_id in tqdm(set(df['trajectory_id'].tolist())):
                user_id = traj_id.split('_')[0]

                # Ignore user if not in training set
                if user_id not in user_id2idx_dict.keys():
                    continue

                # Get POIs idx in this trajectory
                traj_df = df[df['trajectory_id'] == traj_id]
                poi_ids = traj_df['POI_id'].to_list()
                poi_idxs = []
                time_feature = traj_df[args.time_feature].to_list()

                for each in poi_ids:
                    if each in poi_id2idx_dict.keys():
                        poi_idxs.append(poi_id2idx_dict[each])
                    else:
                        # Ignore poi if not in training set
                        continue

                # Construct input seq and label seq
                input_seq = []
                label_seq = []
                for i in range(len(poi_idxs) - 1):
                    input_seq.append((poi_idxs[i], time_feature[i]))
                    label_seq.append((poi_idxs[i + 1], time_feature[i + 1]))

                # Ignore seq if too short
                if len(input_seq) < args.short_traj_thres:
                    continue

                self.input_seqs.append(input_seq)
                self.label_seqs.append(label_seq)
                self.traj_seqs.append(traj_id)

        def __len__(self):
            assert len(self.input_seqs) == len(self.label_seqs) == len(self.traj_seqs)
            return len(self.traj_seqs)

        def __getitem__(self, index):
            return (self.traj_seqs[index], self.input_seqs[index], self.label_seqs[index])

    # %% ====================== Define dataloader ======================
    print('Prepare dataloader...')
    train_dataset = TrajectoryDatasetTrain(train_df)
    val_dataset = TrajectoryDatasetVal(val_df)
    # shuffle：设置为True的时候，每个世代都会打乱数据集
    # collate_fn：如何取样本的，我们可以定义自己的函数来准确地实现想要的功能
    # drop_last：告诉如何处理数据集长度除于batch_size余下的数据。True就抛弃，否则保留
    train_loader = DataLoader(train_dataset,
                              batch_size=args.batch,
                              shuffle=True, drop_last=False,
                              pin_memory=True, num_workers=args.workers,
                              collate_fn=lambda x: x)
    val_loader = DataLoader(val_dataset,
                            batch_size=args.batch,
                            shuffle=False, drop_last=False,
                            pin_memory=True, num_workers=args.workers,
                            collate_fn=lambda x: x)



if __name__ == '__main__':
    args = parameter_parser()
    # The name of node features in Wee/graph_M.csv
    # Wee/graph_M.csv 中节点特征的名称
    args.feature1 = 'checkin_cnt'
    args.feature2 = 'poi_catid'
    args.feature3 = 'latitude'
    args.feature4 = 'longitude'
    args.feature5 = 'group_3'
    train(args)
    # xxxxxx
    # os.system("/usr/bin/shutdown")
