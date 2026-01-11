import json
import os
from collections import defaultdict


run_tags = ["中国戏曲","冶金学","化学","化学工程","土木工程","天文学","摄影","教育","舞蹈","计算机科学","道教"]




if __name__ == "__main__":
    task = 'chinese_simple_qa'
    mapping_dict = {
        'chinese_simple_qa':"./data/mllm_platform/chinese_simple_qa.json",
        "sc_knowledge_v3_0":"./data/mllm_platform/mllm_sc_knowledge_cn_3_0.json",
    }
    folder_dict = {
        'chinese_simple_qa':"./output/CHINESE_SIMPLEQA",
        'sc_knowledge_v3_0':"./output/SC_knowledge_cn_v3_0",
    }
    wait_process = []
    for cur_dir, subdirs, files in os.walk(folder_dict[task], topdown=True, followlinks=False):
        for name in files:
            if name == 'judge_result.jsonl':
                jsonl_path = os.path.join(cur_dir, name)
                wait_process.append(jsonl_path)
    
    sc_knowledge_upload = json.load(open(mapping_dict[task]))

    for jsonl_path in wait_process:
        model_output_ref = defaultdict(dict)
        with open(jsonl_path, 'r') as f:
            print(jsonl_path)
            for line in f:
                data = json.loads(line)
                question = data['question']
                # print(question)
                # print(data['intermediate'])
                model_output = []
                model_output.append(f"### Model Answer:\n {data['model_answer']}")
                if data['intermediate'] is None or data['intermediate'] == '' or len(data['intermediate']) == 0:
                    print('没搜索')
                elif 'GLM' in jsonl_path:
                    round = 1
                    for i in range(len(data['intermediate'])):
                        if data['intermediate'][i]['role'] == 'assistant'and i < len(data['intermediate'])-1:
                            model_output.append(f" ### Search Reasoning:\n {data['intermediate'][i]['reasoning_content']}")
                            model_output.append(f" ### iteration:\n {round}) Tool: {data['intermediate'][i]['tool_calls'][0]['function']} ")
                            model_output.append(f" ### iteration:\n {round}) ")
                            model_output.append(f" ### Search Result:\n {data['intermediate'][i+1]['content']}")
                            round += 1
                else:
                    model_output.append(f" Search Times: {len(data['intermediate'])}")

                    for i in range(len(data['intermediate'])):
                        model_output.append(f" ### Search Reasoning:\n {data['intermediate'][i]['reasoning_content']}")
                        model_output.append(f" ### iteration:\n {data['intermediate'][i]['iteration']}) Search Query: {data['intermediate'][i]['tool_calls'][0]} ")
                        model_output.append(f" ### iteration:\n {data['intermediate'][i]['iteration']}) ")
                        model_output.append(f" ### Search Result:\n {data['intermediate'][i]['tool_results']}")
                result = {
                    "answer": '\n'.join(model_output),
                    "score": (data['score'] if data['score'] == 0 else 2),
                    "level": 3,
                    "comment": (data['reason'] if 'reason' in data else " "),
                }
                result['comment'] = str(result['comment'])
                model_output_ref[question] = result
        final_result = []
        for item in sc_knowledge_upload:
            item = item[0]
            question = item['question']
            if task == 'chinese_simple_qa':
                secondary_category = item['tags'][0]
                if secondary_category not in run_tags:
                    continue
            if question not in model_output_ref.keys():
                print(question)
            item["result"] = model_output_ref[question]
            final_result.append([item])
        exp_name = jsonl_path.split('/')[-2]
        json.dump(final_result, open(jsonl_path.replace('judge_result.jsonl', f'{exp_name}_mllm_platform.json'), 'w'), ensure_ascii=False, indent=4)




