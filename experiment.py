import torch
import pyvene as pv
from pyvene import embed_to_distrib, top_vals, format_token
import torch
import gc
import pandas as pd
import numpy as np
from tqdm import tqdm 
from constant import *
from utils import *
import torch.nn.functional as F
from plotnine import (
    ggplot,
    geom_tile,
    aes,
    facet_wrap,
    theme,
    element_text,
    geom_bar,
    geom_hline,
    scale_y_log10,
    xlab, ylab, ylim,
    scale_y_discrete, scale_y_continuous, ggsave
)
from plotnine.scales import scale_y_reverse, scale_fill_cmap
import os, json
import sys
from transformers import AutoTokenizer, AutoModelForCausalLM
device = "cuda:0" if torch.cuda.is_available() else "cpu"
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


def create_prompt_perclass(test_sentence, list1=example_so_able, list2=example_yet_unable, list3=example_notso_unable, list4=example_notyet_able, k=2):
    examples = []
    few_shot_1 = list1[:k] #random.sample(list1, 2)
    few_shot_2 = list2[-k:]#random.sample(list2, 2)
    few_shot_3 = list3[:k] #random.sample(list1, 2)
    few_shot_4 = list4[-k:]#random.sample(list2, 2)
    

    few_shot = few_shot_1 + few_shot_2+few_shot_3 + few_shot_4
    #random.shuffle(few_shot)
    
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

def normalize_patched_logit_diff(patched_logit_diff,original_average_logit_diff, corrupted_average_logit_diff):
    # Subtract corrupted logit diff to measure the improvement, divide by the total improvement from clean to corrupted to normalise
    # 0 means zero change, negative means actively made worse, 1 means totally recovered clean performance, >1 means actively *improved* on clean performance
    ndiff1 = (patched_logit_diff - corrupted_average_logit_diff) / (
        original_average_logit_diff - corrupted_average_logit_diff
    )

    ndiff2 = (patched_logit_diff - corrupted_average_logit_diff) /corrupted_average_logit_diff

    return ndiff1, ndiff2

def get_logit_diff_llama2(logits, layer=None):
    
    #pos= -1
    #top_vals(tokenizer, distrib[0][pos], n=10)
    unable_logit = logits[47028].item()
    able_logit = logits[481].item()
    log_diff = able_logit - unable_logit

    return log_diff, unable_logit, able_logit


    
def run_example_uninf_model(st, llama, tokenizer_llama, logit=True, key=None, verb=""):
    
    '''
    if verb=='Neg':
        if key==None:
            list1=example_so_unable
            list2=example_yet_able
        elif key=='notyet':
            list2 = example_notyet_unable
            list1 = example_yet_able
            #print(list2)
        elif key=='notso':
            list2 = example_notso_able
            list1 = example_so_unable
            #print(list2)
    else:
        if key==None:
            list1=example_so_able
            list2=example_yet_unable
        elif key=='notyet':
            list2 = example_notyet_able
            list1 = example_yet_unable
        elif key=='notso':
            list2 = example_notso_unable
            list1 = example_so_able
    ''' 
    
    if verb=='Neg':
        k=5
        if key==None:
            list1=example_yet_able
            list2=example_so_unable
            
        elif key=='notyet':
            list1 = example_notso_able
            list2 = example_notyet_unable
            #print(list2)
        elif key=='notso':
            list1 = example_notso_able
            list2 = example_notyet_unable
            #print(list2)
    else:
        k=2
        if key==None:
            list1=example_so_able
            list2=example_yet_unable
        elif key=='notyet':
            list1 = example_notyet_able
            list2 = example_notso_unable
        elif key=='notso':
            list1 = example_notyet_able 
            list2 = example_notso_unable
            
    '''
    if verb=='Neg':
        list1=example_so_unable
        list2=example_yet_able
        list3 = example_notso_able
        list4 = example_notyet_unable
    else:
        list1=example_so_able
        list2=example_yet_unable
        list3 = example_notso_unable
        list4 = example_notyet_able
    ''' 
    #print("create prompt perclass")
    user_prompt_st = create_prompt(st, list1, list2,1) #create_prompt_zeroshot(st)#create_prompt_perclass(st, list1, list2, list3, list4, k=4) #create_prompt(st, list1, list2,k)
    #print(user_prompt_st)
    messages_base = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt_st},
        ]
    input_ids = tokenizer_llama.apply_chat_template(
            messages_base,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(device)
    
    with torch.no_grad():
        res = llama(input_ids, output_hidden_states=False)
    logits_base = res.logits[0][-1].detach().cpu()
    
    if logit==False:
        logits_base = F.softmax(logits, dim=-1)
        
    ldiff_base, unable, able = get_logit_diff_llama2(logits_base)

    del res
    gc.collect()
    torch.cuda.empty_cache()
    return (ldiff_base, unable, able)
    

def get_uninteruppetd_logits(data, model, tokenizer, verb=''):
    base_logits_all = []
    src_logits_all = []
    total_b_ldiff = 0
    total_src_ldiff = 0
    for d in data:
        base_st = d['yet']
        base_logits = run_example_uninf_model(base_st,model, tokenizer, verb=verb)
        base_logits_all.append(base_logits)
        total_b_ldiff+= base_logits[0]

        source_st = d['so']
        src_logits = run_example_uninf_model(source_st,model, tokenizer, verb=verb)
        src_logits_all.append(src_logits)
        total_src_ldiff+= src_logits[0]

    avg_b_ldiff = total_b_ldiff/len(data)
    avg_src_ldiff = total_src_ldiff/len(data)
    return base_logits_all, src_logits_all, avg_b_ldiff, avg_src_ldiff

def get_uninteruppetd_logits2(data, model, tokenizer, verb=''):
    base_logits_all = []
    src_logits_all = []
    total_b_ldiff = 0
    total_src_ldiff = 0
    for d in data:
        base_st = d['notyet']
        base_logits = run_example_uninf_model(base_st,model, tokenizer, key='notyet', verb=verb)
        base_logits_all.append(base_logits)
        total_b_ldiff+= base_logits[0]

        source_st = d['notso']
        src_logits = run_example_uninf_model(source_st,model, tokenizer, key='notso', verb=verb)
        src_logits_all.append(src_logits)
        total_src_ldiff+= src_logits[0]

    avg_b_ldiff = total_b_ldiff/len(data)
    avg_src_ldiff = total_src_ldiff/len(data)
    return base_logits_all, src_logits_all, avg_b_ldiff, avg_src_ldiff

def get_examples(verb, source, base):
    list1_b = None
    list2_b = None
    list1_s = None
    list2_s = None
    
    if verb=='Neg':
        k=5
        if base ==None:
            pass
        elif base=='so' or base=='yet':
            list1_b=example_yet_able
            list2_b=example_so_unable
            
        elif 'notyet' in base:
            list1_b = example_notso_able
            list2_b = example_notyet_unable
            #print(list2)
        elif 'notso' in base:
            list1_b = example_notso_able
            list2_b= example_notyet_unable

        if source == None:
            pass
        elif source=='so' or source=='yet':
            list1_s=example_yet_able
            list2_s=example_so_unable
        elif 'notyet' in source:
            list1_s = example_notso_able
            list2_s = example_notyet_unable
            #print(list2)
        elif 'notso' in source:
            list1_s = example_notso_able
            list2_s= example_notyet_unable
            #print(list2)
    else:
        k=4
        if base ==None:
            pass
        elif base=='so' or base=='yet':
            list1_b=example_so_able
            list2_b=example_yet_unable
        elif 'notyet' in base:
            list1_b = example_notyet_able
            list2_b = example_notso_unable
        elif 'notso' in base:
            list1_b = example_notyet_able 
            list2_b = example_notso_unable

        if source == None:
            pass
        elif source=='so' or source=='yet':
            list1_s=example_so_able
            list2_s=example_yet_unable
        elif 'notyet' in source:
            list1_s = example_notyet_able
            list2_s = example_notso_unable
        elif 'notso' in source:
            list1_s = example_notyet_able 
            list2_s = example_notso_unable

    return list1_b, list2_b, list1_s, list2_s, k
    
def run_single_example_interp_model(d, d_i, llama, tokenizer_llama, df_dict, original_ldiff, corr_ldiff, base, source, w_size=4, logit=True, csv_save_path='', verb_pos=False, verb=''):


    if verb=='Neg':
        k=5
        if base=='so' or base=='yet':
            list1_b=example_yet_able
            list2_b=example_so_unable
            
        elif 'notyet' in base:
            list1_b = example_notso_able
            list2_b = example_notyet_unable
            #print(list2)
        elif 'notso' in base:
            list1_b = example_notso_able
            list2_b= example_notyet_unable
            
        if source=='so' or source=='yet':
            list1_s=example_yet_able
            list2_s=example_so_unable
        elif 'notyet' in source:
            list1_s = example_notso_able
            list2_s = example_notyet_unable
            #print(list2)
        elif 'notso' in source:
            list1_s = example_notso_able
            list2_s= example_notyet_unable
            #print(list2)
    else:
        k=4
        if base=='so' or base=='yet':
            list1_b=example_so_able
            list2_b=example_yet_unable
        elif 'notyet' in base:
            list1_b = example_notyet_able
            list2_b = example_notso_unable
        elif 'notso' in base:
            list1_b = example_notyet_able 
            list2_b = example_notso_unable

        if source=='so' or source=='yet':
            list1_s=example_so_able
            list2_s=example_yet_unable
        elif 'notyet' in source:
            list1_s = example_notyet_able
            list2_s = example_notso_unable
        elif 'notso' in source:
            list1_s = example_notyet_able 
            list2_s = example_notso_unable
    '''
    if 'Neg_Verb' not in csv_save_path:
        if 'notyet' in base and 'yet' in source:
            list1 = example_notyet_able
            list2 = example_yet_unable
        elif 'notyet' in source and 'yet' in base:
            list1 = example_notyet_able
            list2 = example_yet_unable
        elif 'notso' in base and 'so' in source:
            list2 = example_notso_unable
            list1 = example_so_able
        elif 'notso' in source and 'so' in base:
            list2 = example_notso_unable
            list1 = example_so_able
        elif 'notso' in source and 'notyet' in base:
            list1 = example_notyet_able
            list2= example_notso_unable
        elif 'notyet' in source and 'notso' in base:
            list1 = example_notyet_able
            list2= example_notso_unable
        else:
            list1=example_so_able
            list2=example_yet_unable
    else:
        if 'notyet' in base and 'yet' in source:
            list1 = example_yet_able
            list2 = example_notyet_unable
        elif 'notyet' in source and 'yet' in base:
            list1 = example_yet_able
            list2 = example_notyet_unable
        elif 'notso' in base and 'so' in source:
            list1 = example_notso_able
            list2 = example_so_unable
        elif 'notso' in source and 'so' in base:
            list1 = example_notso_able
            list2 = example_so_unable
        elif 'notso' in source and 'notyet' in base:
            list1= example_notso_able
            list2 = example_notyet_unable
        elif 'notyet' in source and 'notso' in base:
            list1= example_notso_able
            list2 = example_notyet_unable
        else:
            list1=example_yet_able
            list2=example_so_unable
    '''
        
    user_prompt_base = create_prompt(d[base],list1_b,list2_b, k=k)
    #print('base:'+user_prompt_base)
    print('base:'+d[base])
    if 'so' in base:
        tok_soyet_base = 'so'
    else:
        tok_soyet_base = 'yet'
        
    messages_base = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt_base},
        ]
    input_ids_base = tokenizer_llama.apply_chat_template(
            messages_base,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(device)
    tokens = []
    for i,ix in enumerate(input_ids_base[0]):
        tok = tokenizer_llama.convert_ids_to_tokens(ix.item())
        tokens.append(tok)

    pos_base_1 =  rindex(tokens, f'Ġ{tok_soyet_base}')
    pos_base_2 = input_ids_base.size(-1)-1
    pos_base = [pos_base_1, pos_base_2]
    st_sentence_base =  rindex(tokens, 'ĠSentence')+2

    
    user_prompt_src = create_prompt(d[source],list1_s,list2_s, k=k)
    messages_src = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt_src},
        ]
    input_ids_src = tokenizer_llama.apply_chat_template(
            messages_src,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(device)
    
    tokens = []
    for i,ix in enumerate(input_ids_src[0]):
        tok = tokenizer_llama.convert_ids_to_tokens(ix.item())
        tokens.append(tok)

    if 'so' in source:
        tok_soyet_source = 'so'
    else:
        tok_soyet_source = 'yet'

    pos_src_1 = rindex(tokens, f'Ġ{tok_soyet_source}')
    pos_src_2 = input_ids_src.size(-1)-1
    pos_src = [pos_src_1, pos_src_2]
    st_sentence_src =  rindex(tokens, 'ĠSentence')+2

    print('source:'+d[source])
    #assert st_sentence_src == st_sentence_base
    
    if verb_pos:
        canonical_verb_pos = get_verb_position(d)#+201 #if prompt changes need to change 201. 201 is the starting of the current sentence
        not_verb_pos = canonical_verb_pos +2 
        if 'not' in base:
            pos_base = pos_base+[not_verb_pos+st_sentence_base]
            pos_verb_base = not_verb_pos+st_sentence_base
        else:
            pos_base = pos_base+[canonical_verb_pos+st_sentence_base]
            pos_verb_base = canonical_verb_pos+st_sentence_base

        if 'not' in source:
            pos_src = pos_src + [not_verb_pos+st_sentence_src]
        else:
            pos_src = pos_src + [canonical_verb_pos+st_sentence_src]
            
    print('src positions:{}'.format(pos_src))
    print('base positions:{}'.format(pos_base))

    for stream in ["block_output", "mlp_activation", "attention_output", "residual_after_attn_b4_norm"]:
        data = []
        end_pos = input_ids_base.size(1)-6
        for layer_i in tqdm(range(32)):
            with torch.no_grad():
                for pos_s, pos_b in zip(pos_src, pos_base):
                    #print(f'{pos_s}===={ pos_b}')
                    intervenable_config = get_intervenable_config_llama_lw(layer_i,component=stream, window=1 if stream == "block_output" else w_size)
                    n_restores = len(intervenable_config.representations)
                    intervenable = pv.IntervenableModel(intervenable_config, llama)
                    _,counterfactual_outputs = intervenable(
                         {"input_ids":input_ids_base},
                         [{"input_ids":input_ids_src}]*n_restores,
                         {
                             "sources->base":(
                                 [[[pos_s]]]*n_restores,
                                 [[[pos_b]]]*n_restores
                             )
                         }
                     )
                    logits = counterfactual_outputs.logits[0][-1].detach().cpu()
                    probits = F.softmax(logits, dim=-1)
                
                    ldiff, unable_logit, able_logit= get_logit_diff_llama2(logits)
                    nldiff = normalize_patched_logit_diff(ldiff, original_ldiff[d_i][0],corr_ldiff[d_i][0])
                    probdiff, unable_prob, able_prob = get_logit_diff_llama2(probits)
                
                    #logit_diff_arr.append(ldiff)
                    del intervenable
                    del counterfactual_outputs
                    gc.collect()
                    torch.cuda.empty_cache()
                    if pos_b==pos_base_1:
                        loc=1
                    elif pos_b== pos_base_2:
                        loc=2
                    elif pos_b== pos_verb_base:
                        loc=3
                    else:
                        loc=0
                        
                    data.append(
                        {
                            "data_i":d_i,
                            "layer": layer_i,
                            "pos": pos_b,
                            "loc":loc,
                            "unable_prob": unable_prob,
                            "able_prob": able_prob,
                            "logit_diff":ldiff,
                            "normalized_ldiff":nldiff,
                            "prob_diff":probdiff 
                        }
                    )
        df_by_blk = df_dict.get(stream,None)
        if df_by_blk is None:
            df_by_blk = pd.DataFrame(data)
        else:
            df = pd.DataFrame(data)
            df_by_blk = pd.concat([df_by_blk, df], ignore_index=True)
        
        df_dict[stream] = df_by_blk
        csv_file = csv_save_path+f"/pyvene_rome_All_{stream}_{w_size}.csv"
        df_dict[stream].to_csv(csv_file)#f"examples/multi_example/base_so/pyvene_rome_All_{stream}_{w_size}.csv")
        
    return df_dict



def run_single_example_token_range(d, d_i, llama, tokenizer_llama, df_dict, source, base, original_ldiff, corr_ldiff, w_size=4, logit=True, csv_save_path='', verb_pos=False, verb=''):


    list1_b, list2_b, list1_s, list2_s, k = get_examples(verb, source, base)
    correct_ans,correct_ans_base= get_correct_answers(verb, source, base)

    if correct_ans=='able':
        crrupt_ans='unable'
        crrupt_ind=1
        correct_ind=2
    else:
        crrupt_ans='able'
        crrupt_ind=2
        correct_ind=1
        
    user_prompt_base = create_prompt(d[base],list1_b,list2_b, k=k)
    #print('base:'+user_prompt_base)
    print('base:'+d[base])
    if 'so' in base:
        tok_soyet_base = 'so'
    else:
        tok_soyet_base = 'yet'
        
    messages_base = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt_base},
        ]
    input_ids_base = tokenizer_llama.apply_chat_template(
            messages_base,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(device)
    tokens = []
    for i,ix in enumerate(input_ids_base[0]):
        tok = tokenizer_llama.convert_ids_to_tokens(ix.item())
        tokens.append(tok)

    pos_base_1 =  rindex(tokens, f'Ġ{tok_soyet_base}')
    pos_base_1_before = [pos_base_1-i for i in range(1,6)]
    pos_base_1_after = [pos_base_1+i for i in range(1,6)]
    pos_base_1_list = pos_base_1_before +[pos_base_1]+pos_base_1_after
    pos_base_1_list.sort()
    
    pos_base_2 = input_ids_base.size(-1)-1
    pos_base_2_list = [pos_base_2-5, pos_base_2-4, pos_base_2-3, pos_base_2-2,pos_base_2-1, pos_base_2]
    pos_base_2_list.sort()
    st_sentence_base =  rindex(tokens, 'ĠSentence')+2

    
    user_prompt_src = create_prompt(d[source],list1_s,list2_s, k=k)
    messages_src = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt_src},
        ]
    input_ids_src = tokenizer_llama.apply_chat_template(
            messages_src,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(device)
    
    tokens = []
    for i,ix in enumerate(input_ids_src[0]):
        tok = tokenizer_llama.convert_ids_to_tokens(ix.item())
        tokens.append(tok)

    if 'so' in source:
        tok_soyet_source = 'so'
    else:
        tok_soyet_source = 'yet'

    pos_src_1 = rindex(tokens, f'Ġ{tok_soyet_source}')
    pos_src_1_before = [pos_src_1-i for i in range(1,6)]
    pos_src_1_after = [pos_src_1+i for i in range(1,6)]
    pos_src_1_list = pos_src_1_before +[pos_src_1]+pos_src_1_after
    pos_src_1_list.sort()
    
    pos_src_2 = input_ids_src.size(-1)-1
    pos_src_2_list = [pos_src_2-5,pos_src_2-4, pos_src_2-3, pos_src_2-2,pos_src_2-1, pos_src_2]
    pos_src_2_list.sort()
    st_sentence_src =  rindex(tokens, 'ĠSentence')+2

    print('source:'+d[source])
    #assert st_sentence_src == st_sentence_base
    
    
            
    print('src positions:{}'.format(pos_src_1_list))
    print('base positions:{}'.format(pos_base_1_list))

    #pos_src_1_list_list = [pos_src_1_list[:i] for i in range(1, len(pos_src_1_list) + 1)]
    #pos_base_1_list_list = [pos_base_1_list[:i] for i in range(1, len(pos_base_1_list) + 1)]

    #pos_src_2_list_list = [pos_src_2_list[:i] for i in range(1, len(pos_src_2_list)+1)]
    #pos_base_2_list_list = [pos_base_2_list[:i] for i in range(1, len(pos_base_2_list)+1)]

    pos_src_1_list_list = [[pos_src_1_list[i]] for i in range(0, len(pos_src_2_list))]
    pos_base_1_list_list = [[pos_base_1_list[i]] for i in range(1, len(pos_base_2_list))]

    pos_src_2_list_list = [[pos_src_2_list[i]] for i in range(0, len(pos_src_2_list))]
    pos_base_2_list_list = [[pos_base_2_list[i]] for i in range(0, len(pos_base_2_list))]

    for stream in ["block_output"]:#, "mlp_activation", "attention_output", "residual_after_attn_b4_norm"]:
        data = []
        end_pos = input_ids_base.size(1)-6
        for layer_i in tqdm(range(32)):
            with torch.no_grad():
                loc_indx = -6
                for pos_s_list, pos_b_list in zip(pos_src_2_list_list, pos_base_2_list_list):
                    print(f'{pos_s_list}===={ pos_b_list}')
                    loc_indx+=1
                    intervenable_config = get_intervenable_config_llama_lw(layer_i,component=stream, window=1 if stream == "block_output" else w_size)
                    n_intervention = len(intervenable_config.representations)
                    intervenable = pv.IntervenableModel(intervenable_config, llama)
                    _,counterfactual_outputs = intervenable(
                         {"input_ids":input_ids_base},
                         [{"input_ids":input_ids_src}]*n_intervention,
                         {
                             "sources->base":(
                                 [[pos_s_list]]*n_intervention,
                                 [[pos_b_list]]*n_intervention
                             )
                         }
                     )
                    logits = counterfactual_outputs.logits[0][-1].detach().cpu()
                    probits = F.softmax(logits, dim=-1)
                
                    curr_logit_trip= get_logit_diff_llama2(logits)
                    
                    curr_ldiff = curr_logit_trip[correct_ind]- curr_logit_trip[crrupt_ind]
                    orldiff = original_ldiff[d_i][correct_ind]-original_ldiff[d_i][crrupt_ind]
                    corrldiff = corr_ldiff[d_i][correct_ind] - corr_ldiff[d_i][crrupt_ind]
                    
                    nldiff = normalize_patched_logit_diff(curr_ldiff,orldiff ,corrldiff)
                    
                    curr_probit_trip = get_logit_diff_llama2(probits)
                    probdiff = curr_probit_trip[correct_ind]-curr_probit_trip[crrupt_ind]
                    
                    #logit_diff_arr.append(ldiff)
                    del intervenable
                    del counterfactual_outputs
                    gc.collect()
                    torch.cuda.empty_cache()
                    
                        
                    data.append(
                        {
                            "data_i":d_i,
                            "layer": layer_i,
                            #"pos": pos_b,
                            "loc":loc_indx,
                            "unable_prob": curr_logit_trip[1],
                            "able_prob": curr_logit_trip[2],
                            "logit_diff":curr_ldiff,
                            "normalized_ldiff":nldiff,
                            "prob_diff":probdiff 
                        }
                    )
        df_by_blk = df_dict.get(stream,None)
        if df_by_blk is None:
            df_by_blk = pd.DataFrame(data)
        else:
            df = pd.DataFrame(data)
            df_by_blk = pd.concat([df_by_blk, df], ignore_index=True)
        
        df_dict[stream] = df_by_blk
        csv_file = csv_save_path+f"/pyvene_rome_All_{stream}_last.csv"
        df_dict[stream].to_csv(csv_file)#f"examples/multi_example/base_so/pyvene_rome_All_{stream}_{w_size}.csv")
        
    return df_dict
    

def run_single_example_interp_model_with_restoration(d, d_i, llama, tokenizer_llama, df_dict, original_ldiff, corr_ldiff, base, source, w_size=4, logit=True, csv_save_path='', verb_pos=False, verb=''):


    #print("base:{}".format(d[f'{base}']))
    #print("src:{}".format(d[f'{source}']))

    list1_b, list2_b, list1_s, list2_s, k = get_examples(verb, source, base)
        
    user_prompt_base = create_prompt(d[base],list1_b,list2_b, k=k)
    #print('base:'+user_prompt_base)
    print('base:'+d[base])
    if 'so' in base:
        tok_soyet_base = 'so'
    else:
        tok_soyet_base = 'yet'
        
    messages_base = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt_base},
        ]
    input_ids_base = tokenizer_llama.apply_chat_template(
            messages_base,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(device)
    tokens = []
    for i,ix in enumerate(input_ids_base[0]):
        tok = tokenizer_llama.convert_ids_to_tokens(ix.item())
        tokens.append(tok)

    pos_base_1 =  rindex(tokens, f'Ġ{tok_soyet_base}')
    pos_base_2 = input_ids_base.size(-1)-1
    pos_base = [pos_base_1, pos_base_2]
    st_sentence_base =  rindex(tokens, 'ĠSentence')+2

    
    user_prompt_src = create_prompt(d[source],list1_s,list2_s, k=k)
    messages_src = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt_src},
        ]
    input_ids_src = tokenizer_llama.apply_chat_template(
            messages_src,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(device)
    
    tokens = []
    for i,ix in enumerate(input_ids_src[0]):
        tok = tokenizer_llama.convert_ids_to_tokens(ix.item())
        tokens.append(tok)

    if 'so' in source:
        tok_soyet_source = 'so'
    else:
        tok_soyet_source = 'yet'

    pos_src_1 = rindex(tokens, f'Ġ{tok_soyet_source}')
    pos_src_2 = input_ids_src.size(-1)-1
    pos_src = [pos_src_1, pos_src_2]
    st_sentence_src =  rindex(tokens, 'ĠSentence')+2

    print('source:'+d[source])
    #assert st_sentence_src == st_sentence_base
    
    if verb_pos:
        canonical_verb_pos = get_verb_position(d)#+201 #if prompt changes need to change 201. 201 is the starting of the current sentence
        not_verb_pos = canonical_verb_pos +2 
        if 'not' in base:
            pos_base = pos_base+[not_verb_pos+st_sentence_base]
            pos_verb_base = not_verb_pos+st_sentence_base
        else:
            pos_base = pos_base+[canonical_verb_pos+st_sentence_base]
            pos_verb_base = canonical_verb_pos+st_sentence_base

        if 'not' in source:
            pos_src = pos_src + [not_verb_pos+st_sentence_src]
        else:
            pos_src = pos_src + [canonical_verb_pos+st_sentence_src]
            
    print('src positions:{}'.format(pos_src))
    print('base positions:{}'.format(pos_base))

    for stream in [ "mlp_output"]:#"mlp_activation",
        data = []
        
        for layer_i in tqdm(range(32)):
            with torch.no_grad():
                for pos_s, pos_b in zip(pos_src, pos_base):
                    #print(f'{pos_s}===={ pos_b}')
                    intervenable_config, n_intervention, n_restores = get_intervenable_config_llama_with_restore(layer_i,32,component=stream)
                    #n_restores = len(intervenable_config.representations)
                    #print('interventions:{}   resrotes:{}'.format(n_intervention,n_restores))
                    intervenable = pv.IntervenableModel(intervenable_config, llama)

                    if n_restores>0:
                         _,counterfactual_outputs = intervenable(
                             {"input_ids":input_ids_base},
                             [{"input_ids":input_ids_src},{"input_ids":input_ids_base}],
                             {
                                 "sources->base":(
                                     [[[pos_s]]]*(n_restores+n_intervention),
                                     [[[pos_b]]]*(n_restores+n_intervention)
                                 )
                             }
                         )
                    else:#last layer. So no restoration for MLP op
                        _,counterfactual_outputs = intervenable(
                             {"input_ids":input_ids_base},
                             [{"input_ids":input_ids_src}],
                             {
                                 "sources->base":(
                                     [[[pos_s]]]*(n_restores+n_intervention),
                                     [[[pos_b]]]*(n_restores+n_intervention)
                                 )
                             }
                         )
                    logits = counterfactual_outputs.logits[0][-1].detach().cpu()
                    probits = F.softmax(logits, dim=-1)
                
                    ldiff, unable_logit, able_logit= get_logit_diff_llama2(logits)
                    nldiff = normalize_patched_logit_diff(ldiff, original_ldiff[d_i][0],corr_ldiff[d_i][0])
                    probdiff, unable_prob, able_prob = get_logit_diff_llama2(probits)
                
                    #logit_diff_arr.append(ldiff)
                    del intervenable
                    del counterfactual_outputs
                    gc.collect()
                    torch.cuda.empty_cache()
                    if pos_b==pos_base_1:
                        loc=1
                    elif pos_b== pos_base_2:
                        loc=2
                    elif pos_b== pos_verb_base:
                        loc=3
                    else:
                        loc=0
                        
                    data.append(
                        {
                            "data_i":d_i,
                            "layer": layer_i,
                            "pos": pos_b,
                            "loc":loc,
                            "unable_prob": unable_prob,
                            "able_prob": able_prob,
                            "logit_diff":ldiff,
                            "normalized_ldiff":nldiff,
                            "prob_diff":probdiff 
                        }
                    )
        df_by_blk = df_dict.get(stream,None)
        if df_by_blk is None:
            df_by_blk = pd.DataFrame(data)
        else:
            df = pd.DataFrame(data)
            df_by_blk = pd.concat([df_by_blk, df], ignore_index=True)
        
        df_dict[stream] = df_by_blk
        csv_file = csv_save_path+f"/pyvene_rome_All_{stream}.csv"
        df_dict[stream].to_csv(csv_file)#f"examples/multi_example/base_so/pyvene_rome_All_{stream}_{w_size}.csv")
        
    return df_dict

def run_single_vocab_projection(d, d_i, llama, tokenizer_llama, df_dict, original_ldiff, corr_ldiff, base, w_size=4, logit=True, csv_save_path=''):

    if not os.path.exists(csv_save_path):
        os.makedirs(csv_save_path)

    if 'so' in base:
        position_tok = 'so'
    else:
        position_tok = 'yet'
    user_prompt_base = create_prompt(d[f'{position_tok}'])
    print(d[f'{position_tok}'])
    messages_base = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt_base},
        ]
    input_ids_base = tokenizer_llama.apply_chat_template(
            messages_base,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(device)
    tokens = []
    for i,ix in enumerate(input_ids_base[0]):
        tok = tokenizer_llama.convert_ids_to_tokens(ix.item())
        tokens.append(tok)

    pos_base_1 =  rindex(tokens, f'Ġ{position_tok}')
    pos_base_1_n1= pos_base_1+1
    pos_base_1_n2 = pos_base_1+2
    pos_base_1_n3 = pos_base_1+3
    
    pos_base_2 = input_ids_base.size(-1)-1
    pos_base_2_b1 = pos_base_2-1
    pos_base_2_b2 = pos_base_2-2
    pos_base_2_b3 = pos_base_2-3
    pos_base_2_b4 = pos_base_2-4
    pos_base_2_b5 = pos_base_2-5
    
    pos_base = [pos_base_1, pos_base_1_n1, pos_base_1_n2, pos_base_1_n3, pos_base_2_b5, pos_base_2_b4, pos_base_2_b3, pos_base_2_b2, pos_base_2_b1, pos_base_2]
    loc_dic = {pos_base_1:1, pos_base_1_n1:11, pos_base_1_n2:12, pos_base_1_n3:13, pos_base_2_b1:21, pos_base_2_b2:22, pos_base_2_b3:23, pos_base_2_b4:24,pos_base_2_b5:25, pos_base_2:2}

    num_hidden_layers = llama.config.num_hidden_layers
    print('base positions:{}'.format(pos_base))
    start = 0
    end = num_hidden_layers
    
    for stream in ["block_output"]:#, "mlp_output", "attention_output", "residual_after_attn_b4_norm"]:
        data = []
        end_pos = input_ids_base.size(1)-6
        
        with torch.no_grad():
            for pos_i in pos_base:
                    #print(f'{pos_s}===={ pos_b}')
                intervenable_config = get_collection_config_all(start,end,stream)
                intervenable = pv.IntervenableModel(intervenable_config, llama)
                collected_op,counterfactual_outputs = intervenable(
                         {"input_ids":input_ids_base},
                         unit_locations={"base":pos_i}
                     )
                collected_op = collected_op[-1]
                del intervenable
                del counterfactual_outputs
                for ci, cop in enumerate(collected_op):
                    ret_val = vocab_projection(cop, llama)
                    logits = ret_val[0][0].detach().cpu()
                    probits = F.softmax(logits, dim=-1)
                
                    ldiff, unable_logit, able_logit= get_logit_diff_llama2(logits)
                    nldiff = normalize_patched_logit_diff(ldiff, original_ldiff[d_i][0],corr_ldiff[d_i][0])
                    probdiff, unable_prob, able_prob = get_logit_diff_llama2(probits)
                
                    #logit_diff_arr.append(ldiff)
                
                    gc.collect()
                    torch.cuda.empty_cache()
                    loc= loc_dic.get(pos_i,0)
                        
                    data.append(
                        {
                            "data_i":d_i,
                            "layer": start+ci,
                            "pos": pos_i,
                            "loc":loc,
                            "unable_prob": unable_prob,
                            "able_prob": able_prob,
                            "logit_diff":ldiff,
                            "normalized_ldiff":nldiff,
                            "prob_diff":probdiff 
                        }
                    )
        df_by_blk = df_dict.get(stream,None)
        if df_by_blk is None:
            df_by_blk = pd.DataFrame(data)
        else:
            df = pd.DataFrame(data)
            df_by_blk = pd.concat([df_by_blk, df], ignore_index=True)
        
        df_dict[stream] = df_by_blk
        csv_save_file =csv_save_path+f"/pyvene_rome_All_{stream}_{position_tok}_5.csv"
        df_dict[stream].to_csv(csv_save_file)
        
    return df_dict

def run_single_logit_sim(d, d_i, llama, tokenizer_llama, df_dict,  base, base_ldiff, csv_save_path='', verb=''):

    print("base:{}".format(d[f'{base}']))

    if 'so' in base:
        position_tok='so'
    elif 'yet' in base:
        position_tok='yet'

        
    list1_b, list2_b, _, _, k = get_examples(verb, None, base)
    _,correct_ans= get_correct_answers(verb, None, base)
    
    if correct_ans=='able':
        crrupt_ans='unable'
        crrupt_ind=1
        correct_ind=2
    else:
        crrupt_ans='able'
        crrupt_ind=2
        correct_ind=1
        
    user_prompt_base = create_prompt(d[f'{base}'], list1_b, list2_b, k)
    
    print(d[f'{position_tok}'])
    messages_base = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt_base},
        ]
    input_ids_base = tokenizer_llama.apply_chat_template(
            messages_base,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(device)
    tokens = []
    for i,ix in enumerate(input_ids_base[0]):
        tok = tokenizer_llama.convert_ids_to_tokens(ix.item())
        tokens.append(tok)

    pos_base_1 =  rindex(tokens, f'Ġ{position_tok}')
    pos_base_1_n1= pos_base_1+1
    pos_base_1_n2 = pos_base_1+2
    pos_base_1_n3 = pos_base_1+3
    
    pos_base_2 = input_ids_base.size(-1)-1
    pos_base_2_b1 = pos_base_2-1
    pos_base_2_b2 = pos_base_2-2
    pos_base_2_b3 = pos_base_2-3
    pos_base_2_b4 = pos_base_2-4
    pos_base_2_b5 = pos_base_2-5
    
    pos_base = [pos_base_1, pos_base_1_n1, pos_base_1_n2, pos_base_1_n3, pos_base_2_b5, pos_base_2_b4, pos_base_2_b3, pos_base_2_b2, pos_base_2_b1, pos_base_2]
    loc_dic = {pos_base_1:1, pos_base_1_n1:11, pos_base_1_n2:12, pos_base_1_n3:13, pos_base_2_b1:21, pos_base_2_b2:22, pos_base_2_b3:23, pos_base_2_b4:24,pos_base_2_b5:25, pos_base_2:2}

    num_hidden_layers = llama.config.num_hidden_layers
    print('base positions:{}'.format(pos_base))
    start = 10
    end = 20 #num_hidden_layers

    logit_dir_vec = get_logit_direction(llama, correct_ans, crrupt_ans)
    for stream in ["attention_output"]:
        data = []
        end_pos = input_ids_base.size(1)-6
        
        with torch.no_grad():
            for pos_i in pos_base:
                    #print(f'{pos_s}===={ pos_b}')
                intervenable_config = get_collection_config_all(start,end,stream)
                intervenable = pv.IntervenableModel(intervenable_config, llama)
                collected_op, counterfactual_outputs = intervenable(
                         {"input_ids":input_ids_base},
                         unit_locations={"base":pos_i}
                     )
                collected_op = collected_op[-1]
                logits = counterfactual_outputs.logits[0][-1].detach().cpu()
                logit_diff_trip =  get_logit_diff_llama2(logits)
                ldiff = logit_diff_trip[correct_ind]-logit_diff_trip[crrupt_ind]
                print('{} <-------------> {}'.format(base_ldiff[d_i][0], ldiff))
                assert ldiff>=0 and abs(base_ldiff[d_i][0]) == ldiff
                
                del intervenable
                del counterfactual_outputs
                for ci, cop in enumerate(collected_op):
                    cop = cop.squeeze(0).squeeze(0)
                    #cop = llama.model.layers[start+ci].post_attention_layernorm(cop)
                    cop = llama.model.norm(cop)
                    #print('logit_dir:{}; attention_op:{}'.format(logit_dir_vec.size(), cop.size()))
                    
                    dot_pro = torch.dot(logit_dir_vec, cop).item()
                    
                
                    #logit_diff_arr.append(ldiff)
                
                    gc.collect()
                    torch.cuda.empty_cache()
                    loc= loc_dic.get(pos_i,0)
                        
                    data.append(
                        {
                            "data_i":d_i,
                            "layer": start+ci,
                            "pos": pos_i,
                            "loc":loc,
                            "unable_prob": logit_diff_trip[1],
                            "able_prob": logit_diff_trip[2],
                            "logit_diff":ldiff,
                            "dot_pro":dot_pro,
                        }
                    )
        df_by_blk = df_dict.get(stream,None)
        if df_by_blk is None:
            df_by_blk = pd.DataFrame(data)
        else:
            df = pd.DataFrame(data)
            df_by_blk = pd.concat([df_by_blk, df], ignore_index=True)
        
        df_dict[stream] = df_by_blk
        csv_save_file =csv_save_path+f"/pyvene_logit_sim_{stream}_{position_tok}_5_norm.csv"
        df_dict[stream].to_csv(csv_save_file)
        
    return df_dict


def run_single_logit_sim_v2(d, d_i, llama, tokenizer_llama, data_dict, base, base_ldiff, csv_save_path='', verb='', stream='', verb_pos= True):

    print("{} base:{}".format(d_i,d[f'{base}']))

    if 'so' in base:
        position_tok='so'
    elif 'yet' in base:
        position_tok='yet'

        
    list1_b, list2_b, _, _, k = get_examples(verb, None, base)
    _,correct_ans= get_correct_answers(verb, None, base)
    
    if correct_ans=='able':
        crrupt_ans='unable'
        crrupt_ind=1
        correct_ind=2
    else:
        crrupt_ans='able'
        crrupt_ind=2
        correct_ind=1
        
    user_prompt_base = create_prompt(d[f'{base}'], list1_b, list2_b, k)
    
    #print(d[f'{position_tok}'])
    messages_base = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt_base},
        ]
    input_ids_base = tokenizer_llama.apply_chat_template(
            messages_base,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(device)
    tokens = []
    for i,ix in enumerate(input_ids_base[0]):
        tok = tokenizer_llama.convert_ids_to_tokens(ix.item())
        tokens.append(tok)

    pos_base_1 =  rindex(tokens, f'Ġ{position_tok}')
    pos_base_1_n1= pos_base_1+1
    pos_base_1_n2 = pos_base_1+2
    pos_base_1_n3 = pos_base_1+3
    st_sentence_base =  rindex(tokens, 'ĠSentence')+2
    
    pos_base_2 = input_ids_base.size(-1)-1
    pos_base_2_b1 = pos_base_2-1
    pos_base_2_b2 = pos_base_2-2
    pos_base_2_b3 = pos_base_2-3
    pos_base_2_b4 = pos_base_2-4
    pos_base_2_b5 = pos_base_2-5
    pos_base =[pos_base_1, pos_base_2] #[pos_base_1, pos_base_1_n1, pos_base_1_n2, pos_base_1_n3, pos_base_2_b5, pos_base_2_b4, pos_base_2_b3, pos_base_2_b2, pos_base_2_b1, pos_base_2]
    
    if verb_pos:
        canonical_verb_pos = get_verb_position(d)#+201 #if prompt changes need to change 201. 201 is the starting of the current sentence
        not_verb_pos = canonical_verb_pos +2 
        if 'not' in base:
            pos_base = pos_base+[not_verb_pos+st_sentence_base]
            pos_verb_base = not_verb_pos+st_sentence_base
        else:
            pos_base = pos_base+[canonical_verb_pos+st_sentence_base]
            pos_verb_base = canonical_verb_pos+st_sentence_base

    pos_verb_base_next = pos_verb_base +1
    pos_base.append(pos_verb_base_next)

    #print('src positions:{}'.format(pos_src))
    #print('base positions:{}'.format(pos_base))
    
    
    loc_dic = {pos_base_1:1, pos_base_1_n1:11, pos_base_1_n2:12, pos_base_1_n3:13, pos_base_2_b1:21, pos_base_2_b2:22, pos_base_2_b3:23, pos_base_2_b4:24,pos_base_2_b5:25, pos_base_2:2, pos_verb_base:3, pos_verb_base_next:31}

    num_hidden_layers = llama.config.num_hidden_layers
    print('base positions:{}'.format(pos_base))
    start = 0
    end = num_hidden_layers

    logit_dir_vec = get_logit_direction(llama, correct_ans, crrupt_ans) #get_logit_direction(llama, 'able', 'unable')
    #print(f"=========================={logit_dir_vec.size()}")
    normalized_logit = F.normalize(logit_dir_vec, p=2, dim=0)
    #for stream in ["attention_output"]:
    if stream == 'block_output': #should have done with attention/mlp. Block already added residual
        data = []
        end_pos = input_ids_base.size(1)-6
        
        with torch.no_grad():
            for pos_i in pos_base:
                    #print(f'{pos_s}===={ pos_b}')
                intervenable_config = get_collection_config_all(start,end,stream)
                intervenable = pv.IntervenableModel(intervenable_config, llama)
                collected_op, counterfactual_outputs = intervenable(
                         {"input_ids":input_ids_base},
                         unit_locations={"base":pos_i}
                     )
                collected_op = collected_op[-1]
                logits = counterfactual_outputs.logits[0][-1].detach().cpu()
                print(f'argmax indx logit :{torch.argmax(logits)}')
                logit_diff_trip =  get_logit_diff_llama2(logits)
                ldiff = logit_diff_trip[correct_ind]-logit_diff_trip[crrupt_ind]
                #print('{} <-------------> {}'.format(base_ldiff[d_i][0], ldiff))
                assert ldiff>=0 and abs(base_ldiff[d_i][0]) == ldiff
                
                del intervenable
                del counterfactual_outputs
                for ci, cop in enumerate(collected_op):
                    cop = cop.squeeze(0).squeeze(0)
                    cop = llama.model.layers[start+ci].post_attention_layernorm(cop)
                    cop = llama.model.norm(cop)

                    #print(f"~~~~~~~~~~~~~~~~~~~~~~~~~~{cop.size()}")
                    normalized_cop =  F.normalize(cop, p=2, dim=0)
                    #print('logit_dir:{}; attention_op:{}'.format(logit_dir_vec.size(), cop.size()))
                    
                    dot_pro = torch.dot(normalized_logit, normalized_cop).item()
                    
                
                    #logit_diff_arr.append(ldiff)
                
                    gc.collect()
                    torch.cuda.empty_cache()
                    loc= loc_dic.get(pos_i,0)

                    if data_dict.get(ci,None) is None:
                        data_dict[ci] = {}
                    
                    #data_dict[ci][loc] = data_dict[ci].get(loc,0)+ dot_pro
                    data_dict[ci].setdefault(loc,[]).append(dot_pro) 
                    
    return data_dict

   
def run_single_example_embedding_interp_model(d, d_i, llama, tokenizer_llama, df_dict, original_ldiff, corr_ldiff, base_st, source_emb= 'so', w_size=4, logit=True, csv_save_path=''):
    #base_st = 'so'
    print(d[base_st])
    user_prompt_base = create_prompt(d[base_st])
    #print(user_prompt_base)
    messages_base = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt_base},
        ]
    input_ids_base = tokenizer_llama.apply_chat_template(
            messages_base,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(device)
    tokens = []
    for i,ix in enumerate(input_ids_base[0]):
        tok = tokenizer_llama.convert_ids_to_tokens(ix.item())
        tokens.append(tok)

    pos_base_1 =  rindex(tokens, 'Ġ'+base_st)
    pos_base_2 = input_ids_base.size(-1)-1
    pos_base = [pos_base_1, pos_base_2]
    hidden_size = llama.config.hidden_size

  
    print('base positions:{}'.format(pos_base))
    
    if source_emb in ['so','yet']:
        tok = 'Ġ'+source_emb
        token_id = tokenizer_llama.convert_tokens_to_ids([tok])[0]
        input_token = torch.tensor([token_id], device=device)
        # Access the embedding layer
        embedding_layer = llama.model.embed_tokens
        embedding_vector = embedding_layer(input_token)  # shape: (1, hidden_size)
        source_representation = embedding_vector[0]
    elif source_emb=='zero':
        source_representation = torch.zeros(hidden_size)
    #else:
        #source_representation = torch.rand(hidden_size)
        
    print('base positions:{}'.format(pos_base))

    for stream in ["block_output", "mlp_output", "attention_output", "residual_after_attn_b4_norm"]:
        data = []
        
        for layer_i in tqdm(range(32)):
            with torch.no_grad():
                
                if source_emb=='noise':
                    source_representation = torch.rand(hidden_size)
                    
                for  pos_b in  pos_base:
                    #print(f'{pos_s}===={ pos_b}')
                    intervenable_config = get_interven_vector_config_llama_lw(layer_i, source_representation,component=stream, window=1 if stream == "block_output" else w_size)
                    n_restores = len(intervenable_config.representations)
                    intervenable = pv.IntervenableModel(intervenable_config, llama)
                    _,counterfactual_outputs = intervenable(
                         {"input_ids":input_ids_base},
                        unit_locations={"base": pos_b}
                     )
                         
                    logits = counterfactual_outputs.logits[0][-1].detach().cpu()
                    probits = F.softmax(logits, dim=-1)
                
                    ldiff, unable_logit, able_logit= get_logit_diff_llama2(logits)
                    nldiff = normalize_patched_logit_diff(ldiff, original_ldiff[d_i][0],corr_ldiff[d_i][0])
                    probdiff, unable_prob, able_prob = get_logit_diff_llama2(probits)
                
                    #logit_diff_arr.append(ldiff)
                    del intervenable
                    del counterfactual_outputs
                    gc.collect()
                    torch.cuda.empty_cache()
                    if pos_b==pos_base_1:
                        loc=1
                    elif pos_b== pos_base_2:
                        loc=2
                    else:
                        loc=0
                        
                    data.append(
                        {
                            "data_i":d_i,
                            "layer": layer_i,
                            "pos": pos_b,
                            "loc":loc,
                            "unable_prob": unable_prob,
                            "able_prob": able_prob,
                            "logit_diff":ldiff,
                            "normalized_ldiff":nldiff,
                            "prob_diff":probdiff 
                        }
                    )
        df_by_blk = df_dict.get(stream,None)
        if df_by_blk is None:
            df_by_blk = pd.DataFrame(data)
        else:
            df = pd.DataFrame(data)
            df_by_blk = pd.concat([df_by_blk, df], ignore_index=True)
        
        df_dict[stream] = df_by_blk
        csv_save_file =csv_save_path+f"/pyvene_ALL_{source_emb}_{stream}_{w_size}.csv"
        df_dict[stream].to_csv(csv_save_file)
        
    return df_dict
    
def run_single_example_attn(d, d_i, llama, tokenizer_llama, df, source, base, original_ldiff, corr_ldiff, fwriten=False, logit=True, csv_save_path='', verb='', verb_pos=False):
    #base = 'so'
    #source = 'yet'
    print("base:{}".format(d[f'{base}']))
    print("src:{}".format(d[f'{source}']))

    list1_b, list2_b, list1_s, list2_s, k = get_examples(verb, source, base)
    user_prompt_base = create_prompt(d[f'{base}'], list1_b, list2_b, k)
    #print(user_prompt_base)
    messages_base = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt_base},
        ]
    input_ids_base = tokenizer_llama.apply_chat_template(
            messages_base,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(device)
    tokens = []
    for i,ix in enumerate(input_ids_base[0]):
        tok = tokenizer_llama.convert_ids_to_tokens(ix.item())
        tokens.append(tok)


    if 'so' in base:
        base_str='so'
    else:
        base_str = 'yet'

    pos_base_1 =  rindex(tokens, f'Ġ{base_str}')
    pos_base_2 = input_ids_base.size(-1)-1
    pos_base = [pos_base_1, pos_base_2]
    st_sentence_base =  rindex(tokens, 'ĠSentence')+2
    #hidden_size = llama.config.hidden_size

    user_prompt_src = create_prompt(d[f'{source}'],list1_s, list2_s, k)
    messages_src = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt_src},
        ]
    input_ids_src = tokenizer_llama.apply_chat_template(
            messages_src,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(device)
    
    tokens = []
    for i,ix in enumerate(input_ids_src[0]):
        tok = tokenizer_llama.convert_ids_to_tokens(ix.item())
        tokens.append(tok)

    if 'so' in source:
        src_str='so'
    else:
        src_str = 'yet'

    pos_src_1 = rindex(tokens, f'Ġ{src_str}')
    pos_src_2 = input_ids_src.size(-1)-1
    pos_src = [pos_src_1, pos_src_2]
    st_sentence_src =  rindex(tokens, 'ĠSentence')+2
    
    
    
    #w_size=4
    num_attention_heads = llama.config.num_attention_heads
    if not os.path.exists(csv_save_path):
        os.makedirs(csv_save_path)
    
    if verb_pos:
        canonical_verb_pos = get_verb_position(d)#+201 #if prompt changes need to change 201. 201 is the starting of the current sentence
        not_verb_pos = canonical_verb_pos +2 
        if 'not' in base:
            pos_base = pos_base+[not_verb_pos+st_sentence_base]
            pos_verb_base = not_verb_pos+st_sentence_base
        else:
            pos_base = pos_base+[canonical_verb_pos+st_sentence_base]
            pos_verb_base = canonical_verb_pos+st_sentence_base

        if 'not' in source:
            pos_src = pos_src + [not_verb_pos+st_sentence_src]
        else:
            pos_src = pos_src + [canonical_verb_pos+st_sentence_src]

    print('src positions:{}'.format(pos_src))
    print('base positions:{}'.format(pos_base))
    
    for stream in ["head_attention_value_output"]:#"block_output", "mlp_activation", "attention_output",
        data = []
        
        for layer_i in tqdm(range(8,18)):#range(32)
            intervenable_config,num_restores = path_patching_config(layer_i, 32,component="head_attention_value_output", unit="h.pos")
            intervenable = pv.IntervenableModel(intervenable_config, llama)
            for head in range(num_attention_heads):
                with torch.no_grad():
                    for pos_s, pos_b in zip(pos_src, pos_base):
                        _,counterfactual_outputs = intervenable(
                             {"input_ids":input_ids_base},
                            [{"input_ids": input_ids_src},{"input_ids": input_ids_base}],
                            {"sources->base": ((
                                [[[[head]], [[pos_s]]]]+[[[pos_s]]]*num_restores, 
                                [[[[head]], [[pos_b]]]]+[[[pos_b]]]*num_restores
                            ))}
                        )
                        #print(counterfactual_outputs)
                        logits = counterfactual_outputs.logits[0][-1].detach().cpu()
                        probits = F.softmax(logits, dim=-1)
                
                        ldiff, unable_logit, able_logit= get_logit_diff_llama2(logits)
                        nldiff1, nldiff2 = normalize_patched_logit_diff(ldiff, original_ldiff[d_i][0],corr_ldiff[d_i][0])
                        probdiff, unable_prob, able_prob = get_logit_diff_llama2(probits)
                
                    #logit_diff_arr.append(ldiff)
                    #del intervenable
                        del counterfactual_outputs
                        gc.collect()
                        torch.cuda.empty_cache()
                        if pos_b==pos_base_1:
                            loc=1
                        elif pos_b== pos_base_2:
                            loc=2
                        else:
                            loc=3
                        data.append(
                            {
                                "data_i":d_i,
                                "layer": layer_i,
                                "head":head, "pos": pos_b, 
                                "loc":loc,
                                "unable_prob": unable_prob, 
                                "able_prob": able_prob, 
                                "logit_diff":ldiff, 
                                "normalized_ldiff_nanda":nldiff1,
                                "normalized_ldiff_ioi":nldiff2,
                                "prob_diff":probdiff
                            }
                        )
    if df is None:
        df = pd.DataFrame(data)
        fwriten= True
    else:
        new_df =  pd.DataFrame(data)
        df = pd.concat([df, new_df], ignore_index=True)
            
    csv_save_file =csv_save_path+f"/pyvene_pathpatching_ALL_Restoration_example_{source}2{base}.csv"
    df.to_csv(csv_save_file)
    return df, csv_save_file



def run_interventionAtt_exp(data, model, tokenizer, source, base, original_ldiff, corr_ldiff,  w_size=4, csv_save_path='', verb='', verb_pos=False):
    intersection_ind = get_data_indices(verb, source, base, original_ldiff, corr_ldiff )
    df = None
    for rel_indx, d_i in enumerate(intersection_ind):
        d =data[d_i]
        print("running on data {}".format(d))
        df, csv_save_file = run_single_example_attn(d, d_i, model, tokenizer, df,  source, base, original_ldiff, corr_ldiff, fwriten= d_i==0, logit=True, csv_save_path=csv_save_path, verb=verb, verb_pos=verb_pos)
        if rel_indx==10:
            break
    return df, csv_save_file


def run_intervention_logit_dir(data, model, tokenizer,  base, base_ldiff,   csv_save_path='', verb='', verb_pos=False):
    _,correct_ans= get_correct_answers(verb, None, base)
    intersection_ind = get_correct_indices(base_ldiff, correct_ans)
    df_dict = {}
    for rel_indx, d_i in enumerate(intersection_ind):
        d =data[d_i]
        print("running on data {}".format(d))
        df_dict = run_single_logit_sim(d, d_i, model, tokenizer, df_dict,  base, base_ldiff, csv_save_path=csv_save_path, verb=verb)
        #if rel_indx==10:
            #break
    return df_dict

def run_intervention_logit_dir_v2(data, model, tokenizer,  base, base_ldiff,   csv_save_path='', verb='', verb_pos=False):
    _,correct_ans= get_correct_answers(verb, None, base)
    intersection_ind = get_correct_indices(base_ldiff, correct_ans)
    data_dict = {}
    stream = 'block_output'
    for rel_indx, d_i in enumerate(intersection_ind):
        d =data[d_i]
        print("running on data {}".format(d))
        data_dict = run_single_logit_sim_v2(d, d_i, model, tokenizer, data_dict,  base, base_ldiff, csv_save_path=csv_save_path, verb=verb, stream=stream)
        #if rel_indx==10:
            #break
    data = []
    for k,v in data_dict.items():
        for loc, sim in v.items():
            data.append(
                {
                    'layer':k,
                    'loc':loc,
                    'sim':sim,
                    'avg_sim':sum(sim)/len(intersection_ind)
                }
            )
    df = pd.DataFrame(data)
    csv_save_file =csv_save_path+f"/{base}_{stream}.csv"
    df.to_csv(csv_save_file)
    return df
    
def run_intervention_embedding_exp(data, model, tokenizer, original_ldiff, corr_ldiff, base_st='so', w_size=4, source_emb= 'noise', csv_save_path=''):
    df_dict = {}
    for d_i, d in enumerate(data):
        print("running on data {} given as:\n src:{}\nbase:{}".format(d_i, source_emb, d[base_st]))
        df_dict= run_single_example_embedding_interp_model(d, d_i, model, tokenizer, df_dict, original_ldiff, corr_ldiff, base_st= base_st, w_size=w_size, source_emb= source_emb, logit=True, csv_save_path=csv_save_path)
        #break
    return df_dict


def get_data_indices(verb, source, base, original_ldiff, corr_ldiff ):
    #df_dict = {}
    if verb=="Neg":
        if source =='so':
            correrct_ans_s='unable'
        elif source =='notso':
            correrct_ans_s='able'
        elif source =='yet':
            correrct_ans_s='able'
        elif source =='notyet':
            correrct_ans_s='unable'

        if base =='so':
            correrct_ans_b='unable'
        elif base =='notso':
            correrct_ans_b='able'
        elif base =='yet':
            correrct_ans_b='able'
        elif base =='notyet':
            correrct_ans_b='unable'
    else:
        if source =='so':
            correrct_ans_s='able'
        elif source =='notso':
            correrct_ans_s='unable'
        elif source =='yet':
            correrct_ans_s='unable'
        elif source =='notyet':
            correrct_ans_s='able'

        if base =='so':
            correrct_ans_b='able'
        elif base =='notso':
            correrct_ans_b='unable'
        elif base =='yet':
            correrct_ans_b='unable'
        elif base =='notyet':
            correrct_ans_b='able'

    source_ind = get_correct_indices(original_ldiff, correrct_ans_s)
    base_ind = get_correct_indices(corr_ldiff, correrct_ans_b)
    
    intersection_ind = source_ind & base_ind
    print(f'total examples for {source}-->{base} exp:{len(intersection_ind)}')
    return intersection_ind
    
def run_intervention_exp(data, model, tokenizer, source, base, original_ldiff, corr_ldiff,  w_size=4,csv_save_path='', verb_pos = False, verb=''):
    df_dict = {}
    
    intersection_ind = get_data_indices(verb, source, base, original_ldiff, corr_ldiff )
    #print(f'total examples for {source}-->{base} exp:{len(intersection_ind)}')
    
    #for d_i, d in enumerate(data):
    for rel_indx, d_i in enumerate(intersection_ind):
        #print("running on data {} given as:\n{}".format(d_i, d))
        print("running on data {}".format(d_i))
        d = data[d_i]
        
        df_dict= run_single_example_interp_model_with_restoration(d, d_i, model, tokenizer, df_dict, original_ldiff, corr_ldiff, base, source, w_size=w_size, csv_save_path=csv_save_path, verb_pos=verb_pos, verb=verb)#run_single_example_interp_model
        #if rel_indx==10:
            #break
        
    return df_dict


def run_intervention_token_range(data, model, tokenizer, source, base, original_ldiff, corr_ldiff,  w_size=4,csv_save_path='', verb_pos = False, verb=''):
    df_dict = {}
    
    intersection_ind = get_data_indices(verb, source, base, original_ldiff, corr_ldiff )
    #print(f'total examples for {source}-->{base} exp:{len(intersection_ind)}')
    
    #for d_i, d in enumerate(data):
    for rel_indx, d_i in enumerate(intersection_ind):
        #print("running on data {} given as:\n{}".format(d_i, d))
        print("running exp token_range on data {}".format(d_i))
        d = data[d_i]
        
        df_dict= run_single_example_token_range(d, d_i, model, tokenizer, df_dict, source, base, original_ldiff, corr_ldiff,  w_size=w_size, csv_save_path=csv_save_path, verb_pos=verb_pos, verb=verb)#run_single_example_interp_model
        if rel_indx==10:
            break
        
    return df_dict
    
    
def run_collection_exp(data, model, tokenizer, original_ldiff, corr_ldiff, base, w_size=4, csv_save_path=''):
    df_dict = {}
    for d_i, d in enumerate(data):
        #if d_i>2:
            #break
        print("running on data {} given as:\nbase:{}".format(d_i, d[base]))
        df_dict= run_single_vocab_projection(d, d_i, llama, tokenizer_llama, df_dict, original_ldiff, corr_ldiff, base, w_size=w_size, logit=True, csv_save_path=csv_save_path)
    return df_dict

    
def run_averaging(df_dict,loc=1):
    avg_df = {}
    for k,df in df_dict.items():
        df_by_loc = get_average_over_examples(df, loc=loc)
        avg_df[k] = df_by_loc
    return avg_df


def plotting_main():
    #pyvene_ALL_noise_mlp_output_4.csv
    img_save_path = 'images/embedding_intervension/'
    csv_save_path = 'examples/embedding_intervension'
    source_emb= 'noise'
    img_save_path = os.path.join(img_save_path, source_emb)
    if not os.path.exists(img_save_path):
        os.makedirs(img_save_path)
        
    w_size=4
    df_dict={}
    loc=1
    for stream in ["block_output", "mlp_output", "attention_output", "residual_after_attn_b4_norm"]:
        csv_fname = f'pyvene_ALL_{source_emb}_{stream}_{w_size}.csv'
        csv_ffname = os.path.join(csv_save_path,csv_fname)
        print('reading: '+csv_ffname)
        df_dict[stream] = pd.read_csv(csv_ffname)
    avg_df= run_averaging(df_dict,loc=loc)
    
    for k, df_avg_loc in avg_df.items():
        title = f'substitute intervention at {k} with {source_emb} vector at {loc_str[loc]}'
        plot = plot_function_df(df_avg_loc, title)
                #display(plot)
        save_plot(plot, img_save_path, stream=k, w_size=w_size, loc=loc)


def run_save_Activation(data, model,tokenizer, verb, last_token=True):
    pv_config, collectors = get_attention_head_activation_config(32)
    collected_model = pv.IntervenableModel(pv_config, model)
    labels=[]
    all_layer_wise_activations={}
    all_head_wise_activations={}
    for d_i, d in enumerate(data):
        for base in ['so','yet','notso','notyet']:
            print(f"=========={d_i}\t{d[base]}")
            list1_b, list2_b, _, _, k = get_examples(verb, None, base)
            _,correct_ans= get_correct_answers(verb, None, base)
    
            if correct_ans=='able':
                label=1
            else:
                label=0
            labels.append(label)
            user_prompt_base = create_prompt(d[base], list1_b, list2_b, 0)
    
   
            messages_base = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt_base},
                ]
         
            
            input_ids_base = tokenizer.apply_chat_template(
                    messages_base,
                    add_generation_prompt=True,
                    return_tensors="pt"
                ).to(device)

            tokens = []
            for i,ix in enumerate(input_ids_base[0]):
                tok = tokenizer.convert_ids_to_tokens(ix.item())
                tokens.append(tok)


            if 'so' in base:
                base_str='so'
            else:
                base_str = 'yet'

            pos_base_1 =  rindex(tokens, f'Ġ{base_str}')

            if last_token:
                pos_base_1 =-1
        
            layer_wise_activations, head_wise_activations, _ = get_llama_activations_pyvene(collected_model, collectors, input_ids_base,pos_base_1)
            #print('============{}'.format(layer_wise_activations.shape))
            #print('============{}'.format(head_wise_activations.shape))
            
            for layer in range(32):
                last_token_activation = layer_wise_activations[layer, pos_base_1, :].copy()  # (D,)
                all_layer_wise_activations.setdefault(layer,[]).append(last_token_activation)
        
                # For head-wise, also extract only last token
                last_token_head_activation = head_wise_activations[layer].copy()  # (H*d_head,)
                #print('============{}'.format(last_token_head_activation.shape))
                all_head_wise_activations.setdefault(layer,[]).append(last_token_head_activation)

     # Ensure features directory exists
    os.makedirs(f'features/{verb}', exist_ok=True)
    
    for layer in range(32):    
        all_layer_wise_activations[layer] = np.array(all_layer_wise_activations[layer], dtype=np.float32)  # (N, D)
        print(f"Saving layer wise activations: l{layer} ")
        np.save(f'features/{verb}/llama_layer_wise_{layer}.npy', all_layer_wise_activations[layer])

        print(f"Saving head wise activations: l{layer}")
        all_head_wise_activations[layer] = np.array(all_head_wise_activations[layer], dtype=np.float32)  # (N, H*d_head)
        print('============{}'.format(all_head_wise_activations[layer].shape))
        np.save(f'features/{verb}/llama_head_wise_{layer}.npy', all_head_wise_activations[layer])
        
    
    labels = np.array(labels, dtype=np.int32)  # (N,)
    print(labels.shape)
   

    print("Saving labels")
    np.save(f'features/{verb}/llama_labels.npy', labels)

    #print("Saving layer wise activations")
    #np.save(f'features/{verb}/llama_layer_wise.npy', all_layer_wise_activations)
    
    #print("Saving head wise activations")
    #np.save(f'features/{verb}/llama_head_wise.npy', all_head_wise_activations)


def run_save_MLP_Activation(data, model,tokenizer, verb, last_token=True):
    pv_config, collectors = get_attention_MLP_activation_config(32)
    collected_model = pv.IntervenableModel(pv_config, model)
    labels=[]
    all_MLP_wise_activations={}
    for d_i, d in enumerate(data):
        for base in ['so','yet','notso','notyet']:
            print(f"=========={d_i}\t{d[base]}")
            list1_b, list2_b, _, _, k = get_examples(verb, None, base)
            _,correct_ans= get_correct_answers(verb, None, base)
    
            if correct_ans=='able':
                label=1
            else:
                label=0
            labels.append(label)
            user_prompt_base = create_prompt(d[base], list1_b, list2_b, 0)
    
   
            messages_base = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt_base},
                ]
         
            
            input_ids_base = tokenizer.apply_chat_template(
                    messages_base,
                    add_generation_prompt=True,
                    return_tensors="pt"
                ).to(device)

            tokens = []
            for i,ix in enumerate(input_ids_base[0]):
                tok = tokenizer.convert_ids_to_tokens(ix.item())
                tokens.append(tok)


            if 'so' in base:
                base_str='so'
            else:
                base_str = 'yet'

            pos_base_1 =  rindex(tokens, f'Ġ{base_str}')

            if last_token:
                pos_base_1 =-1
        
            mlp_wise_hidden_states = get_llama_MLP_activations_pyvene(collected_model, collectors, input_ids_base,pos_base_1)
            #print('============{}'.format(layer_wise_activations.shape))
            #print('============{}'.format(head_wise_activations.shape))
            
            for layer in range(32):
        
                # For head-wise, also extract only last token
                last_token_head_activation = mlp_wise_hidden_states[layer].copy()  # (H*d_head,)
                #print('============{}'.format(last_token_head_activation.shape))
                all_MLP_wise_activations.setdefault(layer,[]).append(last_token_head_activation)

     # Ensure features directory exists
    os.makedirs(f'features/{verb}', exist_ok=True)
    
    for layer in range(32):    
        all_MLP_wise_activations[layer] = np.array(all_MLP_wise_activations[layer], dtype=np.float32)  # (N, D)
        print(f"Saving layer wise MLP OP: l{layer} ")
        np.save(f'features/{verb}/llama_layer_wise_{layer}_MLP.npy', all_MLP_wise_activations[layer])
    
    labels = np.array(labels, dtype=np.int32)  # (N,)

   

    print("Saving labels")
    np.save(f'features/{verb}/llama_labels.npy', labels)

    #print("Saving layer wise activations")
    #np.save(f'features/{verb}/llama_layer_wise.npy', all_layer_wise_activations)
    
    #print("Saving head wise activations")
    #np.save(f'features/{verb}/llama_head_wise.npy', all_head_wise_activations)

if __name__ == "__main__":
    #plotting_main()
    filepath = 'sentence_pairs_with_not.json' #'sentences_negative_verb.json' #'sentence_pairs_with_not.json' #'sentences_negative_verb_126_more.json'  #'sentence_pairs_with_not_130_more.json'
    data = read_data_file(filepath=filepath)#(filepath='small_set.json')
    #print(data)
    '''
    for d_i,d in enumerate(data):
        print(d_i)
        #print(d)
        d['so']= d['so'].replace(' able', ' ___')
        d['yet'] = d['yet'].replace(' unable',' ___'dd)
        d['notso']= d['notso'].replace(' unable', ' ___')
        d['notyet']= d['notyet'].replace(' able', ' ___')
        data[d_i]=d
        #print(d)
    '''
    
    model_id = "/srv/data1/abhidipbhatt/models/llama/Meta-Llama-3-8B-Instruct"
    tokenizer_llama = AutoTokenizer.from_pretrained(model_id)
    llama = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        #device_map="auto",
    )
    llama.to(device)

    verb='normal'
    if 'negative_verb' in filepath:
        verb = 'Neg'

    experiment = ''#'feature_collection'#'token_range_act'#
    smaller_itr = False
    
    
    if experiment == 'feature_collection':
        run_save_MLP_Activation(data, llama,tokenizer_llama, verb, last_token=False)
        sys.exit() 
        
    yet_all, so_all, avg_yet, avg_so = get_uninteruppetd_logits(data, llama, tokenizer_llama, verb=verb)
    not_yet_all, not_so_all, avg_not_yet, avg_not_so = get_uninteruppetd_logits2(data, llama, tokenizer_llama, verb=verb)
    acc, precision, recall = get_accuracy(so_all, yet_all, not_so_all, not_yet_all, verb=verb)
    
    print(acc)
    print("---precision----")
    print(precision)
    print("---recall----")
    print(recall)
    sys.exit() 
    
    sources = ['so','yet','notyet','notso']#,'so', 'yet', 'notyet','notso']#, 'notyet','notso']
    bases = ['yet','so','notso','notyet']#,'notso','notyet','yet', 'so']#, 'notso','notyet']

    src_all = [so_all, yet_all,  not_yet_all, not_so_all]#, so_all, yet_all, not_yet_all, not_so_all]#, not_yet_all, not_so_all]
    bse_all = [yet_all, so_all, not_so_all, not_yet_all]#, not_so_all, not_yet_all, yet_all, so_all]#, not_so_all, not_yet_all]
    #source= 'yet'
    #base='notyet'
    itr=0
    
    for source, base, s_all, b_all in zip(sources,bases, src_all,bse_all ):
        
         #'act_patching_restoration'#'logit_sim_v2' #'path_patching' #logit_sim' #'vocab_proj', 'feature_collection'
        
        csv_save_path = f'examples/{verb}_Verb/{experiment}_after_Peng/base_{base}_source_{source}' #'examples/embedding_intervension/replace_yet_with_/'
        if experiment in ['logit_sim','vocab_proj','feature_collection']:
            csv_save_path = f'examples/{verb}_Verb/{experiment}_after_Peng/base_{base}'
            smaller_itr = True

        if not os.path.exists(csv_save_path):
            os.makedirs(csv_save_path)
    #source_emb= 'noise'
    
        if smaller_itr and itr>3:
            break
        itr+=1
        
        for w_s in [4]:#[2,4,6#10
            verb_pos= False
            if 'not' in source or 'not' in base:
                verb_pos=True
            if 'act_patching' in experiment:
                df_dict = run_intervention_exp(data, llama, tokenizer_llama, source, base, s_all, b_all, w_size=w_s, csv_save_path= csv_save_path, verb_pos=verb_pos, verb=verb)
            elif experiment == 'token_range_act':
                df_dict = run_intervention_token_range(data, llama, tokenizer_llama, source, base, s_all, b_all, w_size=w_s, csv_save_path= csv_save_path, verb_pos=verb_pos, verb=verb)
            elif experiment == 'logit_sim':
                df_dict = run_intervention_logit_dir(data, llama, tokenizer_llama,base, b_all,csv_save_path=csv_save_path, verb=verb)
            elif experiment == 'logit_sim_v2':
                print("------- running logit_sim_v2 --------------")
                df = run_intervention_logit_dir_v2(data, llama, tokenizer_llama,base, b_all,csv_save_path=csv_save_path, verb=verb)
            elif experiment == 'path_patching':
                df, csv_save_file=run_interventionAtt_exp(data, llama, tokenizer_llama, source, base, s_all, b_all,  w_size=4, csv_save_path=csv_save_path, verb=verb, verb_pos=verb_pos)
            elif experiment =='vocab_proj':
                run_collection_exp(data, llama, tokenizer_llama, s_all, b_all, base, w_size=w_s, csv_save_path= csv_save_path)
            #elif experiment == 'feature_collection':
                #run_save_Activation(data, llama,tokenizer_llama, verb)
            #run_intervention_exp(data, llama, tokenizer_llama, source, base, yet_all, not_yet_all, w_size=w_s, csv_save_path= csv_save_path, verb_pos=True) #run_collection_exp(data, llama, tokenizer_llama, src_all, base_all,  w_size=w_s, csv_save_path= csv_save_path)
            #run_intervention_embedding_exp(data, llama, tokenizer_llama, so_all, yet_all,  base_st='yet', w_size=4, source_emb= 'zero',  csv_save_path= csv_save_path)
    
    
    '''
        for loc in [1,2]:
            avg_df= run_averaging(df_dict,loc)
            for stream, df in avg_df.items():
                title = f'vocab proj stream at {loc_str[loc]}'
                plot = plot_function_df(df_avg_loc, title)
                #display(plot)
                save_plot(plot, img_save_path, stream=stream, w_size=w_size, loc=loc)
    '''
    
    #print(not_yet_all)
    ##print(avg_not_so)
    #print(yet_all)
    ##print(avg_so)
    #print(not_so_all)
    #print(so_all)
    #print(acc)
    
    
     
        

        