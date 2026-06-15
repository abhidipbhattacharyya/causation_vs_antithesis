import pandas as pd
import numpy as np
from tqdm import tqdm 
from constant import *
from utils import *
import shap
from functools import partial
import scipy as sp
import os, json
import sys
from transformers import AutoTokenizer, AutoModelForCausalLM
import spacy
nlp = spacy.load("en_core_web_sm") 

device = "cuda:0" if torch.cuda.is_available() else "cpu"

system_prompt = """
You are an AI language model trained to choose between the words "able" and "unable" to complete a partially written sentence. Your decision should be based on the meaning of the sentence and its implied relationship, such as causation or contrast.

Carefully review the provided examples. Then, for each new sentence, output only the correct word: "able" or "unable".

Do not provide explanations. Do not output anything else.
""".strip()

example_template = ['John got the train this morning, {} he was ___ to reach on time.', 'The team practiced all week, {} they were ___ to perform well.', 'Lena studied hard, {} she was ___ to pass the exam.', 'The dog ran fast, {} it was ___ to catch the rabbit.', 'Ram attended lectures, {} he was ___ to complete the course.']
example_template_not = ['John did not get the train this morning, {} he was ___ to reach on time.', 'The team did not practice all week, {} they were ___ to perform well.', 'Lena did not study hard, {} she was ___ to pass the exam.', 'The dog could not ran fast, {} it was ___ to catch the rabbit.', 'Ram did not attend lectures, {} he was ___ to complete the course.']
example_so_able = [(ex.format('so'),'able') for ex in example_template]
example_yet_unable = [(ex.format('yet'),'unable') for ex in example_template]

example_notso_unable = [(ex.format('so'),'unable') for ex in example_template_not]
example_notyet_able = [(ex.format('yet'),'able') for ex in example_template_not]


example_template_neg_verb = ['He watched TV all day, {} he was ___ to pass the exam.', 'She smokes cigarettes, {} she was ___ to run for 10k.', 'She eats junk food, {} she was ___ to lose the weight.', 'He procrastinates daily, {} he was ___ to meet the deadline.', 'He skips practice, {} he was ___ to make the team.']
example_so_unable = [ (ex.format('so'),'unable') for ex in example_template_neg_verb]
example_yet_able = [ (ex.format('yet'),'able') for ex in example_template_neg_verb]

example_template_neg_verb_not = ['He did not watch TV all day, {} he was ___ to pass the exam.', 'She did not smoke cigarettes, {} she was ___ to run for 10k.', 'She does not eat junk food, {} she was ___ to lose the weight.', 'He does not procrastinates daily, {} he was ___ to meet the deadline.', 'He did not skip practice, {} he was ___ to make the team.']
example_notso_able = [ (ex.format('so'),'able') for ex in example_template_neg_verb_not]
example_notyet_unable = [ (ex.format('yet'),'unable') for ex in example_template_neg_verb_not]

import random 

def create_prompt(test_sentence, list1=example_so_able, list2=example_yet_unable, k=4):
    examples = []
    few_shot_1 = list1[:k] #random.sample(list1, 2)
    few_shot_2 = list2[:k]#random.sample(list2, 2)

    few_shot = []# few_shot_1 + few_shot_2
    #random.shuffle(few_shot)
    for f1,f2 in zip(few_shot_1, few_shot_2):
        few_shot.extend([f1,f2])
    
    formatted_prompt = "Examples:\n\n"
    for i, (sent, label) in enumerate(few_shot, 1):
        formatted_prompt += f"{i}. Sentence: {sent}\n   Answer: {label}\n\n"
        
    formatted_prompt += 'Now complete the following:\n\n'

    formatted_prompt += f"{len(few_shot)+1}. Sentence: {test_sentence}\n   Answer:"
    
    
    return formatted_prompt
    

def create_prompt_zeroshot(test_sentence):   
    formatted_prompt= 'Complete the following:\n\n'
    formatted_prompt += f"1. Sentence: {test_sentence}\n   Answer:"
    return formatted_prompt

def concat_tensors(tensor_list):
    """
    Concatenate a list of 1D or 2D tensors along the last dimension
    and returns a 2D tensor of shape (batch, features)
    """
    processed = []
    for t in tensor_list:
        t = t if t.dim() == 2 else t.unsqueeze(1)  # make 2D if 1D
        processed.append(t)
    return torch.cat(processed, dim=1)
    
def predict_token_logit(test_sentence, tokenizer, model, token_index =0):
    #print(test_sentence)
    messages_base = []
    tokenizer.pad_token = tokenizer.eos_token
    for t in test_sentence:
        user_prompt_base = create_prompt_zeroshot(t)
        mb = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt_base},
            ]
        messages_base.append(mb)
    input_ids_base = tokenizer.apply_chat_template(
            messages_base,
            add_generation_prompt=True,
            return_tensors="pt",
            padding=True,
        ).to(device)
    #print(input_ids_base.size())
    with torch.no_grad():
        outputs = model(input_ids_base)
        # last-token logits
        logits = outputs.logits[:, -1, :]
        able_logits = logits[:,481]
        unable_logits = logits[:,47028]
        #print("=={}".format(unable_logits.size()))
        merged = concat_tensors([able_logits, unable_logits])
        #print(merged.size())
        #print("-----")
        #probits = F.softmax(logits, dim=-1).float().cpu().numpy()
        #token_logit = logits[:, token_index]
        op = merged.float().cpu().numpy()
        scores = (np.exp(op).T / np.exp(op).sum(-1)).T
        val = sp.special.logit(scores[:, token_index])
    return val#token_logit.float().cpu().numpy()

def normalize_signed(arr):
    return arr / np.max(np.abs(arr))
def make_json_safe(x):
    if isinstance(x, dict):
        return {k: make_json_safe(v) for k, v in x.items()}
    elif isinstance(x, list):
        return [make_json_safe(v) for v in x]
    elif isinstance(x, np.ndarray):
        return x.tolist()
    elif isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().tolist()
    else:
        return x  


def get_verb_position(data):
    so = data['so']
    yet = data['yet']
    notso = data['notso']
    notyet = data['notyet']
    doc = nlp(so)
    verb_pos = -1
    verb = None
    #print(doc)
    for i,token in enumerate(doc):
        if token.pos_ == "VERB":
            verb_pos=i
            verb = token.text
            break
    return verb_pos
    
def run_experiment(model, data, tokenizer, verb, class_label=0):
    new_func = partial(predict_token_logit, tokenizer=tokenizer, model=model, token_index=class_label)
    result_dic = {}
    verb_poses = []
    for d_i, d in enumerate(data):
        vpos = get_verb_position(d)
        verb_poses.append(vpos)
        
    for base in ['so','yet']:#,'notso','notyet']:
        total_sham = [0 for _ in range(7)]
        data_count = 0
        base_all = []
        actual_val_all = []
        all_token_seq =[]
        all_shap_val=[]
        for d_i, d in enumerate(data):
            #if d_i==3:
                #break
            test_sentence = d[base]
            explainer = shap.Explainer(new_func, tokenizer)
            shap_values = explainer([test_sentence])
            #print(type(shap_values[0]))
            values = shap_values[0].values
            norm_sham_val = normalize_signed(values) #(-1,1)
            expected_pred = shap_values[0].base_values
            tokens = shap_values[0].data
            actual_val = expected_pred + values.sum()
            #print(test_sentence)
            print('ix={}/base={}/type={} E[f(x)]= {}, f(x)={}'.format(d_i, base, base, expected_pred, actual_val))
            print("--------------")
            
            base_all.append(expected_pred)
            actual_val_all.append(actual_val)
            all_token_seq.append(tokens)
            all_shap_val.append(values.tolist())

            soyet_index = np.where(tokens == ' {}'.format(base))[0][0]
            sat_verb_index = verb_poses[d_i]+1 #2
            interesting_ind= [sat_verb_index]+[soyet_index+sni for sni in range(6)]
            interesting_score = [norm_sham_val[sni] for sni in interesting_ind]
            total_sham = [total_sham[i]+interesting_score[i] for i in range(7)]
            data_count +=1

        result_dic[base] = {'selected_avg':[t/data_count for t in total_sham], 'base_all':base_all, 'actual_run_all':actual_val_all, 'all_token_seq':all_token_seq, "all_shap_val":all_shap_val}
    return result_dic


def run_experiment_NOT(model, data, tokenizer, verb, class_label=0):
    new_func = partial(predict_token_logit, tokenizer=tokenizer, model=model, token_index=class_label)
    result_dic = {}
    verb_poses = []
    for d_i, d in enumerate(data):
        vpos = get_verb_position(d) +1 +2
        verb_poses.append(vpos)
        
    for base in ['notso','notyet']:
        total_sham = [0 for _ in range(8)]
        data_count = 0
        base_all = []
        actual_val_all = []
        all_token_seq =[]
        all_shap_val=[]
        for d_i, d in enumerate(data):
            #if d_i==3:
                #break
            test_sentence = d[base]
            soyet=base[3:]
            explainer = shap.Explainer(new_func, tokenizer)
            shap_values = explainer([test_sentence])
            #print(type(shap_values[0]))
            values = shap_values[0].values
            norm_sham_val = normalize_signed(values) #(-1,1)
            expected_pred = shap_values[0].base_values
            tokens = shap_values[0].data
            actual_val = expected_pred + values.sum()
            #print(test_sentence)
            print('ix={}/base={}/type={} E[f(x)]= {}, f(x)={}'.format(d_i, base, soyet, expected_pred, actual_val))
            print("--------------")
            
            base_all.append(expected_pred)
            actual_val_all.append(actual_val)
            all_token_seq.append(tokens)
            all_shap_val.append(values.tolist())

            
            print(soyet)
            soyet_index = np.where(tokens == ' {}'.format(soyet))[0][0]
            not_index= 3
            sat_verb_index = verb_poses[d_i]# 4
            interesting_ind= [not_index, sat_verb_index]+[soyet_index+sni for sni in range(6)]
            interesting_score = [norm_sham_val[sni] for sni in interesting_ind]
            total_sham = [total_sham[i]+interesting_score[i] for i in range(len(interesting_score))]
            assert len(total_sham)==8
            data_count +=1

        result_dic[base] = {'selected_avg':[t/data_count for t in total_sham], 'base_all':base_all, 'actual_run_all':actual_val_all, 'all_token_seq':all_token_seq, "all_shap_val":all_shap_val}
    return result_dic
                 

if __name__ == "__main__":
    #plotting_main()
    filepath = 'sentences_negative_verb.json' #'sentences_negative_verb.json' #'sentence_pairs_with_not.json' #'sentences_negative_verb_126_more.json'  #'sentence_pairs_with_not_130_more.json'
    data = read_data_file(filepath=filepath)#(filepath='small_set.json')
    
    model_id = "/srv/data1/abhidipbhatt/models/llama/Meta-Llama-3-8B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model= AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        #device_map="auto",
    )
    model.to(device)

    verb='normal'
    if 'negative_verb' in filepath:
        verb = 'Neg'

    print("----- input and model is read")
    save_dir = f'sham_readings/{verb}'
    os.makedirs(save_dir, exist_ok=True)
    print("----shaping now-----")
    result_dic = run_experiment_NOT(model, data, tokenizer, verb, class_label=0)#0 for able. log odd is calculated wrt able
    save_path = os.path.join(save_dir, "shap_so_yet_NOT_30.json")
    with open(save_path,'w') as f:
        json.dump(make_json_safe(result_dic),f)