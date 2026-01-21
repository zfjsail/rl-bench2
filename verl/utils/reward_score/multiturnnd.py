import math
import numpy as np
import json
# from sklearn.metrics import average_precision_score
import re

def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """
    基于异常检测的Average Precision (AP)分数计算最终奖励
    参考ERANK论文的排序reward设计
    
    关键设计：
    - 分数范围0-9：0=异常，9=正常
    - 真实标签：0=异常，1=正常
    - 重视对异常的召回（异常应该得到低分）
    - 使用listwise reward思想，考虑全局排序
    """

    turn_rewards = []
    all_responses = extra_info['interaction_additional_data'][1:]
    
    def extract_value(text):
        """从模型输出中提取0-9的值"""
        if '<thinking>' in text or '<think>' in text:
            # 先去除思考过程部分
            text = re.sub(r'<thinking>.*?</thinking>', '', text, flags=re.DOTALL)
            text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
        try:
            res = json.loads(text)
            if 'value' in res:
                value = res['value']
                # 确保值在0-9范围内
                return max(0, min(9, int(value)))
        except:
            pass


        
    
        # 尝试从剩余内容中解析JSON
        try:
            # 查找JSON格式的对象
            json_match = re.search(r'\{.*?"value".*?\}', text, flags=re.DOTALL)
            if json_match:
                json_str = json_match.group()
                res = json.loads(json_str)
                if 'value' in res:
                    value = res['value']
                    return max(0, min(9, int(value)))
        except:
            pass
            
        # 如果JSON解析失败，直接查找数字
        match = re.search(r'\d+', text)
        if match:
            value = int(match.group())
            return max(0, min(9, value))

        return None
    
    # 提取所有轮次的预测值和真实标签
    predicted_scores = []
    true_labels = []

    for turn_response, true_label in zip(all_responses, ground_truth):        
        predicted_value = extract_value(turn_response['turn_response'])
        predicted_scores.append(predicted_value)
        true_labels.append(true_label)

     # 计算每个轮次的reward
    for pred_value, true_label in zip(predicted_scores, true_labels):
        # 关键设计：reward应该基于预测值和真实标签的匹配度
        # true_label: 0=异常, 1=正常
        # pred_value: 0-9, 其中0-3通常表示异常，6-9通常表示正常
        if pred_value is None:
            format_reward = 0.0
            pred_value = 5
        else:
            format_reward = 0.2

        deviation = abs(pred_value - true_label)
        turn_reward = 1.0 - (deviation / 9.0)  # 归一化到[0,1]
        turn_rewards.append(turn_reward+format_reward)

    # 计算最终奖励：使用AP-like的计算方式
    final_reward = _compute_reward(predicted_scores, true_labels)
    rewards = 0.5 * final_reward + 0.5 * np.mean(turn_rewards)
    return {
        "score": rewards,
        "turn_reward": np.mean(turn_rewards),
        "final_reward": final_reward,
    }


def _compute_reward(
    predicted_scores,
    true_labels,
    *,
    anomaly_threshold=2,   # label ≤ 2 视为强异常
    normal_threshold=7,    # label ≥ 7 视为正常
    lambda_rank=0.7,       # listwise 权重
    margin=1.0             # ordinal margin
):
    """
    predicted_scores: List[float]  # 0–9, 越小越异常
    true_labels: List[int]         # 0–9, 越小越异常
    return: float  (raw reward, 约在 [-1.0, 0.4])
    """

    scores = np.asarray(predicted_scores, dtype=float)
    labels = np.asarray(true_labels, dtype=int)
    n = len(scores)

    if n == 0:
        return 0.0

    # ------------------------------------------------
    # 1. 全局排序（越小越异常）
    # ------------------------------------------------
    order = np.argsort(scores)
    rank = np.empty_like(order)
    rank[order] = np.arange(1, n + 1)

    # ------------------------------------------------
    # 2. 异常 / 正常集合
    # ------------------------------------------------
    strong_anomaly = labels <= anomaly_threshold
    normal = labels >= normal_threshold

    if not strong_anomaly.any() or not normal.any():
        return 0.0

    anomaly_ranks = rank[strong_anomaly]
    normal_ranks = rank[normal]

    phi_min = anomaly_ranks.min()
    phi_max = anomaly_ranks.max()

    # ------------------------------------------------
    # 3. Listwise Rank Reward（主）
    # ------------------------------------------------
    rank_reward = 0.0
    count = 0

    # 强异常：越靠前越好
    for r in anomaly_ranks:
        rank_reward += 1.0 / r
        count += 1

    # 正常：不能压异常
    for r in normal_ranks:
        if r <= phi_max:
            rank_reward += -1.0 / phi_min
        else:
            rank_reward += 0.1
        count += 1

    rank_reward /= max(count, 1)

    # ------------------------------------------------
    # 4. Ordinal（逐位）Reward（辅）
    # ------------------------------------------------
    ordinal_reward = 0.0
    pair_count = 0

    for i in range(n):
        for j in range(n):
            if labels[i] < labels[j]:  # i 更异常
                diff = scores[j] - scores[i]
                violation = max(0.0, margin - diff)
                ordinal_reward -= violation
                pair_count += 1

    if pair_count > 0:
        ordinal_reward /= pair_count

    # ------------------------------------------------
    # 5. 合成
    # ------------------------------------------------
    final_reward = (
        lambda_rank * rank_reward
        + (1.0 - lambda_rank) * ordinal_reward
    )

    return float(final_reward)