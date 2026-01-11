
import re, os
import ast
from itertools import cycle
from threading import Lock
from openai import OpenAI
import requests
openai_api_key = "token-abc123"
import json
import multiprocessing
from collections import defaultdict

def get_judge_model(openai_api_base_list):
    return judge_client_pool.get_next(openai_api_base_list)

def get_judge_output(judge_input, client, model_name):
    print("response")
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": judge_input}], ######
        max_tokens=8192
    )
    # print("response", response)
    return response.choices[0].message.content

def _compute_score(model_response, ground_truths, eos_token, user_question, judge_model_url, key_point):
    if "<|im_start|>" in model_response:
        pred = model_response.rsplit("<|im_start|>", 1)[-1].rsplit("</think>", 1)[-1]
    else:
        pred = model_response
    judge_input = get_prompt(pred, ground_truths, user_question, key_point)

    print("#####################################################", judge_model_url)
    client, model_name = get_judge_model(judge_model_url)
    # print(judge_input)
    response = get_judge_output(judge_input, client, model_name).rsplit("</think>", 1)[-1]
    if 'Judgement:' in response:
        
        response = response.split('Judgement:')[-1].strip()
    if '1' in response:
        acc_reward = 1.0
        return {"score": acc_reward, "error_code": 1}
    elif '0' in response:
        return {"score": 0, "error_code": 2}
    else:
        print(f' [WARNING] resp format error {response=}')
        return {"score": 0, "error_code": 3}
    
def compute_score(model_response, ground_truths, key_point, **kwargs):
    eos_token = kwargs.get('eos_token', "<|im_end|>")
    judge_model_url = kwargs.get('judge_model_url', None)
    print('url',judge_model_url)
    assert judge_model_url is not None, f"judge_model_url not set for llmjudge reward!"
    if kwargs.get('check_eos_flag', False):

        if not model_response.rstrip().endswith(eos_token):
            return {"score": INCORRECT_SCORE, "error_code": 0}
        
    return _compute_score(model_response, ground_truths, eos_token, kwargs["user_question"], judge_model_url, key_point)

class JudgeClientPool:
    """Caches OpenAI clients and rotates usage to improve API throughput."""

    def __init__(self):
        self._lock = Lock()
        self._pools = {}

    def _create_pool(self, openai_api_base_list):
        clients = []
        model_names = []
        for api_base in openai_api_base_list:
            client = OpenAI(
                api_key=openai_api_key,
                base_url=api_base,
            )
            clients.append(client)
            try:
                response = requests.get(f"{api_base}/models", timeout=10)
                # response.raise_for_status()
                models = response.json()
                model_names.append(models['data'][0]['id'])
            except KeyError:
                model_names.append("qwq32B")
                
        return {
            "clients": clients,
            "model_names": model_names,
            "indices": cycle(range(len(clients))),
        }

    def get_next(self, openai_api_base_list):
        key = tuple(openai_api_base_list)
        pool = self._pools.get(key)
        if pool is None:
            pool = self._create_pool(openai_api_base_list)
            with self._lock:
                existing = self._pools.get(key)
                if existing is None:
                    self._pools[key] = pool
                else:
                    pool = existing
        with self._lock:
            idx = next(pool["indices"])
        return pool["clients"][idx], pool["model_names"][idx]