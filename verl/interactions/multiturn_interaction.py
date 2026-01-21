import logging
import os
import re
import json
from typing import Any, Optional, List, Dict
from uuid import uuid4
import math
from .base import BaseInteraction
import numpy as np
logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class MultiTurnInteraction(BaseInteraction):
    """Interaction for multi-turn tasks with new data format.
    
    Simplified multi-turn interaction that tracks predictions against ground truth.
    
    Data Format:
    {
        "data_source": "multiturn_1",
        "messages": [
            {"role": "system", "content": "..."},
            {"role": "user", "content": "Question 1"},
            {"role": "assistant", "content": "Answer 1"},
            {"role": "user", "content": "Question 2"},
            {"role": "assistant", "content": "Answer 2"},
            ...
        ]
    }
    """

    def __init__(self, config: dict):
        super().__init__(config)
        self._instance_dict = {}
        self._other_dict = {}

    async def start_interaction(
        self,
        instance_id: Optional[str] = None,
        **kwargs
    ) -> str:
        """Start a new multi-turn interaction instance.
        
        Args:
            instance_id: The instance ID. If None, a UUID will be generated.
            **kwargs: Additional arguments for future extensibility
        
        Returns:
            The instance ID
        """

        # print(f"debuggerinfo: interaction_kwargs: {interaction_kwargs}")
        # print(f"debuggerinfo: kwargs: {kwargs}")
        # logger.info(f"debuggerinfo: interaction_kwargs: {interaction_kwargs}")
        # logger.info(f"debuggerinfo: kwargs: {kwargs}")
        # exit() # debug


        if instance_id is None:
            instance_id = str(uuid4())
        messages = kwargs['messages']
        ground_truth = kwargs['ground_truth']   

        # Initialize: put system + first user in messages, first assistant as labels
        all_user_messages = [msg for msg in messages if msg.get("role") == "user"]
        all_assistant_messages = [msg for msg in messages if msg.get("role") == "assistant"]
        max_turns = len(all_assistant_messages)
        
        # Store main fields in _instance_dict (consistent with gsm8k)
        self._instance_dict[instance_id] = {
            "response": [],
            "ground_truth": ground_truth,
            "reward": 0.0,
        }
        
        # Store other fields in _other_dict
        self._other_dict[instance_id] = {
            "all_messages": messages,
            "all_user_messages": all_user_messages,
            "all_assistant_messages": all_assistant_messages,
            "current_turn": 0,
            "max_turns": max_turns,
            "turn_rewards": [],
        }


        return instance_id

    async def generate_response(
        self,
        instance_id: str,
        cur_messages: list[dict[str, Any]],
        **kwargs
    ) -> tuple[bool, str, float, dict]:
        """Process generated response and return next turn.
        
        该函数包含以下功能：
        1. 解析生成的回答，提取0-9的值
        2. 根据ground_truth标签计算turn reward
        3. 在对话历史中加入 assistant 的回复
        4. 计算当前轮数和是否达到最大轮数
        5. 如果未完成，准备下一轮的对话和标签
        
        Args:
            instance_id: The instance ID
            cur_messages: 当前对话消息列表
            **kwargs: Additional arguments
        
        Returns:
            Tuple of (should_terminate, response, reward, additional_data)
        """
        instance = self._instance_dict[instance_id]
        other = self._other_dict[instance_id]
        
        # 第一轮直接跳过，不计算reward，直接返回下一轮信息
        if other["current_turn"] == 0:
            # 移动到下一轮
            other["current_turn"] += 1
            # 检查是否应该终止
            should_terminate = False
            response = other["all_user_messages"][other["current_turn"]]['content']
            # 第一轮不计算reward，返回0
            additional_data = {
                "turn": other["current_turn"],
                "max_turns": other["max_turns"],
                "reward": 0.0,
                "is_first_turn": True,
            }
            return should_terminate, response, 0.0, additional_data
        
        # 提取最后一条消息（assistant的回复）
        cur_response = cur_messages[-1]['content']
        
        # 从assistant回复中提取0-9的值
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
        
        pred_value = extract_value(cur_response)
        
        # 获取当前轮次的真实标签
        true_label = instance["ground_truth"][other["current_turn"] - 1]
        
        # 计算turn reward：基于预测值和真实标签的匹配度
        # true_label: 0=异常, 1=正常
        # pred_value: 0-9, 其中0-3通常表示异常，6-9通常表示正常
        if pred_value is None:
            format_reward = 0.0
            pred_value = 5
        else:
            format_reward = 0.2

        deviation = abs(pred_value - true_label)
        reward = 1.0 - (deviation / 9.0) + format_reward  # 归一化到[0,1]
        
        # 保存回复
        content = ""
        for i in range(len(cur_messages) - 1, -1, -1):
            item = cur_messages[i]
            if item.get("role") == "assistant":
                content = item.get("content")
                break
        
        instance["response"].append(content)
        
        # 保存轮次数据
        other["turn_rewards"].append(reward)
        
        # 移动到下一轮
        other["current_turn"] += 1
        
        # 检查是否应该终止
        should_terminate = other["current_turn"] >= other["max_turns"]
        
        # 准备下一轮的用户消息或空字符串（如果终止）
        if should_terminate:
            response = ""
        else:
            response = other["all_user_messages"][other["current_turn"]]['content']
        
        # 构造返回数据
        additional_data = {
            "turn": other["current_turn"],
            "max_turns": other["max_turns"],
            "reward": reward,
            "turn_response": cur_response,
            "pred_value": pred_value,
            "true_label": true_label,
        }
        return should_terminate, response, reward, additional_data


    async def finalize_interaction(self, instance_id: str, **kwargs) -> None:
        """Finalize the interaction and clean up resources.
        
        Args:
            instance_id: The instance ID
            **kwargs: Additional arguments for future extensibility
        """

        if instance_id in self._instance_dict:
            del self._instance_dict[instance_id]
        if instance_id in self._other_dict:
            del self._other_dict[instance_id]