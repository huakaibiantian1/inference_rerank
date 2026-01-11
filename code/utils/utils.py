

def get_judge_model(openai_api_base_list):
    return judge_client_pool.get_next(openai_api_base_list)

def _compute_score(model_response, ground_truths, eos_token, user_question, judge_model_url):
    pred = model_response.rsplit("<|im_start|>", 1)[-1].rsplit("</think>", 1)[-1]
    judge_input = get_prompt(pred, ground_truths, user_question)
    client, model_name = get_judge_model(judge_model_url)
    print(model_name)
    # print(judge_input)
    response = get_judge_output(judge_input, client, model_name).rsplit("</think>", 1)[-1]
    print(response)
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

def get_qwq_model_output(judge_input, client, model_name):
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": judge_input}],
        max_tokens=8192
    )
    return response.choices[0].message.content

def compute_score(model_response, ground_truths, **kwargs):
    eos_token = kwargs.get('eos_token', "<|im_end|>")
    judge_model_url = kwargs.get('judge_model_url', None)
    assert judge_model_url is not None, f"judge_model_url not set for llmjudge reward!"
    if kwargs.get('check_eos_flag', False):

        if not model_response.rstrip().endswith(eos_token):
            return {"score": INCORRECT_SCORE, "error_code": 0}
        
    return _compute_score(model_response, ground_truths, eos_token, kwargs["user_question"], judge_model_url)
