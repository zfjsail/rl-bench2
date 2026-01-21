import logging
import os
import re
from typing import Any, Optional, List, Dict
from uuid import uuid4
import math
from .base import BaseInteraction
import numpy as np

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class MultiTurnInteractionNonFixed(BaseInteraction):
    """Interaction for multi-turn tasks with non-fixed token generation (flexible response length).
    
    This class handles multi-turn interactions where responses can be of variable length,
    unlike the fixed single-token generation version. It tracks predictions against ground truth.
    
    Data Format:
    {
        "data_source": "multiturn_nonfixed",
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
        self.reward_func = config.get('reward_type', 'default')  # Custom reward function type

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

    def _calculate_reward(self, res_text: str, label: str, response_logprobs: list) -> tuple[float, dict]:
        """Calculate reward for non-fixed token generation.
        
        This method computes reward based on the full response text and logprobs,
        suitable for variable-length generation. The specific reward calculation
        logic can be customized based on the task requirements.
        
        Args:
            res_text: Generated text response (stripped and lowercased)
            label: Ground truth label text (stripped and lowercased)
            response_logprobs: List of logprob dictionaries for all tokens in the response
        
        Returns:
            Tuple of (reward, metadata)
        """
        # TODO: Implement your custom reward calculation logic here
        # This is a placeholder that can be filled in based on your specific requirements
        
        # Example: Simple exact match reward
        if label == res_text:
            turn_reward = 1.0
        else:
            turn_reward = 0.0
        
        reward = turn_reward
        
        # Metadata for debugging and analysis
        metadata = {
            "turn_reward": turn_reward,
            "response_length": len(res_text.split()),
            "label_length": len(label.split()),
        }
        
        return reward, metadata

    async def generate_response(
        self,
        instance_id: str,
        cur_messages: list[dict[str, Any]],
        response_logprobs: list,
        **kwargs
    ) -> tuple[bool, str, float, dict]:
        """Process generated response and return next turn.
        
        This function handles:
        1. Parsing the generated response text
        2. Computing reward based on response and labels
        3. Adding assistant's response to conversation history
        4. Tracking turn count and determining if max turns reached
        5. Preparing next turn's conversation and labels if not complete
        
        Args:
            instance_id: The instance ID
            cur_messages: Current conversation message list
            response_logprobs: List of logprob information for all tokens in the response
            **kwargs: Additional arguments
        
        Returns:
            Tuple of (should_terminate, response, reward, additional_data)
        """
        instance = self._instance_dict[instance_id]
        other = self._other_dict[instance_id]
        
        # Extract the last message (assistant's response)
        response = cur_messages[-1]['content']
        res_text = response.strip().lower()
        
        # Get the label for current turn
        label = other["all_assistant_messages"][other["current_turn"]]['content']
        label_text = label.strip().lower()
        
        # Calculate reward using custom method
        reward, metadata = self._calculate_reward(res_text, label_text, response_logprobs)
        
        # Save response
        content = ""
        for i in range(len(cur_messages) - 1, -1, -1):
            item = cur_messages[i]
            if item.get("role") == "assistant":
                content = item.get("content")
                break
        
        instance["response"].append(content)
        
        # Save turn data
        other["turn_rewards"].append(reward)
        other["turn_logprobs"].append(response_logprobs)
        
        # Move to next turn
        other["current_turn"] += 1
        
        # Check if should terminate
        should_terminate = other["current_turn"] >= other["max_turns"]
        
        # Prepare next turn's user message or empty string (if terminate)
        if should_terminate:
            response = ""
        else:
            response = other["all_user_messages"][other["current_turn"]]['content']
        
        # Construct return data
        additional_data = {
            "turn": other["current_turn"],
            "max_turns": other["max_turns"],
            "reward": reward,
            "reward_func": self.reward_func,
            **metadata,  # Include reward_func specific metadata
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


