from llm_sdk import Small_LLM_Model
from .cmm_llm import CallMeMaybe_LLM_Model
import json
import argparse
from pathlib import Path
import numpy as np
import math


def softmax(logits: list[float]) -> list[float]:
    max_logit = max(logits)              # stability trick
    exps = [math.exp(x - max_logit) for x in logits]
    s = sum(exps)
    return [x / s for x in exps]


def argmax(logits):
    return int(np.argmax(logits))


def push_json_chunk(src: list[str], chunk: str) -> bool:
    src.append(chunk)
    temp = ''.join(src)
    print(temp)

    try:
        json.loads(temp)
    except json.JSONDecodeError:
        return False
    return True


def cleanup_json(src: list[str], prompt:str , reset_as_well=True) -> object:
    obj = json.loads(''.join(src))
    return_obj = {}
    return_obj['prompt'] = prompt
    for valid_prop in ["fn_name", "args"]:
        try:
            if obj[valid_prop]:
                return_obj[valid_prop] = obj[valid_prop]
        except KeyError:
            continue
    if reset_as_well:
        src = []
    return return_obj


def main():

    # model = Small_LLM_Model()
    # path = model.get_path_to_vocabulary_json()
    # print(path)
    model = CallMeMaybe_LLM_Model()
    print(CallMeMaybe_LLM_Model.model_config.get('slots'))
    print(model.__class__.model_config.get('slots') )



def HARD_main():
    """
    Yahoo
    """

    MAX_TOKENS_LIMIT = 256
    EOT_TOKEN_ID = 16141
    try:
        parser = argparse.ArgumentParser(
            description="Parser for call me maybe"
        )
        parser.add_argument("--input",
                            type=str,
                            default="data/input/function_calling_tests.json",
                            help="Input file")
        parser.add_argument("--output",
                            type=str,
                            default="data/output/function_calling_results.json",
                            help="Output file")
        args = parser.parse_args()

        input_path = Path(args.input)
        output_path = Path(args.output)
        definition_path = 'data/input/functions_definition.json'

        print(f"Reading from {input_path}")
        print(f"Writing to {output_path}")
        args = parser.parse_args()

        with open(input_path, "r") as f:
            prompts = json.load(f)
        with open(definition_path, "r") as f:
            f_def = json.load(f)
        
        model = Small_LLM_Model()
        items = []

        # each_prompt = "Reverse the string 'world'"
        # each_prompt = "Greet shrek"
        # each_prompt = "Is 4 an even number?"

        for k in prompts:
            json_result = ["{", '"fn_name"', ":"]
            # each_prompt = "Substitute the word 'cat' with 'dog' in 'The cat sat on the mat with another cat'"
            each_prompt = k['prompt']
            prompt = "You are helpful JSON generator, you will response only a valid JSON, no explanation.\n"
            prompt += 'You always return JSON in this format { "fn_name": "fn_xxx", "args": {"xxx": "yyy"}\n'
            prompt += f"From provided JSON: {f_def}, choose the best function and arguments to solve this question."
            prompt += f"Question: {each_prompt}"
            prompt += 'Answer: { "fn_name" : '

            print("===========================================")
            print(prompt)
            print("===========================================")
            torch_tensors = model._encode(prompt)

            ids = torch_tensors[0].tolist()

            for i in range(0, MAX_TOKENS_LIMIT):
                out = model.get_logits_from_input_ids(ids)
                next_token_id = argmax(out)
                decoded = model._decode([next_token_id])

                if push_json_chunk(json_result, decoded):
                    obj = cleanup_json(json_result, each_prompt)                
                    items.append(obj)
                    break

                if next_token_id == EOT_TOKEN_ID:
                    break

                ids.append(next_token_id)

    except Exception as e:
        print(e)
        raise e

    with open(output_path, "w") as f:
        print("FINALLY:")
        print(items)
        json.dump(items, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    main()
