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
from transformers import get_linear_schedule_with_warmup
import datetime
from typing import Union
from torch.nn import CrossEntropyLoss

#from interventions import *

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

def intervention_config(intervention_site, intervention_type, layer, num_dims):
    """Generate intervention config."""
    intervenable_config = pv.IntervenableConfig([
        {
            "layer": layer,
            "component": intervention_site,
            "intervention_type": CollectIntervention
        },
        {
            "layer": layer,
            "component": intervention_site,
            "intervention_type": intervention_type,
            "low_rank_dimension": num_dims
        }
    ])
    return intervenable_config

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

index_map = {'able':481,
                'Ġable':3025,
                'ĠAble':74950,
                'unable':47028,
                'Ġunable':12153,
                'Unable':17512,
                'ĠUnable':42544
    }

def get_organized_data_all(data,tokenizer_llama, verb, max_batch_size=5):

    bases = ['yet','so','notso','notyet']
    sources = ['so','yet','notyet','notso']
    sort_by_size = {}
    for base, src in zip(bases, sources):
        #base = 'so'
        #src= 'yet'

        if 'so' in base:
            position_tok='so'
        elif 'yet' in base:
            position_tok='yet'

        correct_ans = None
        list1_b, list2_b, list1_s, list2_s, k = get_examples(verb, src, base)

        #sort_by_size_clean = {}
        #sort_by_size_corr={}
        #sort_by_size = {}
        batch = []
        for i,d in enumerate(data):
            correct_ans = d[f'{src}_ans']
            correct_ans_idx = index_map[correct_ans]
            #print(correct_ans)
            user_prompt_clean = create_prompt(d[f'{base}'], list1_b, list2_b, 0)
            messages_clean = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt_clean},
                ]
            input_ids_clean = tokenizer_llama.apply_chat_template(
                    messages_clean,
                    add_generation_prompt=True,
                    return_tensors="pt"
                )
            #sort_by_size_clean.setdefault(int(input_ids_clean.size(1)), []).append(input_ids_clean[0])
            tokens =[]
            for i,ix in enumerate(input_ids_clean[0]):
                tok = tokenizer_llama.convert_ids_to_tokens(ix.item())
                tokens.append(tok)

            pos_base_1 =  rindex(tokens, f'Ġ{position_tok}')
            pos_base_2 = input_ids_clean.size(-1)-1


            user_prompt_corr = create_prompt(d[f'{src}'], list1_s, list2_s, 0)
            messages_corr= [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt_corr},
                ]
            input_ids_corr = tokenizer_llama.apply_chat_template(
                    messages_corr,
                    add_generation_prompt=True,
                    return_tensors="pt"
                )
            data_tuple = (input_ids_clean[0], input_ids_corr[0], pos_base_1, pos_base_2, correct_ans_idx)
            #sort_by_size_corr.setdefault(int(input_ids_corr.size(1)), []).append(input_ids_corr[0])
            sort_by_size.setdefault(int(input_ids_clean.size(1)), []).append(data_tuple)

    clean_batch_list = []
    corr_batch_list = []
    pos1_batch_list = []
    pos2_batch_list = []
    correct_ans_batch_list= []

    for k,v in sort_by_size.items():
        num_prompts = len(v)
        for idx in range(0, num_prompts, max_batch_size):
            end = min(idx+max_batch_size, num_prompts)
            cur_batch = v[idx:end]

            clean_batch = [tup[0] for tup in cur_batch]
            corr_batch = [tup[1] for tup in cur_batch]
            pos1_batch = [tup[2] for tup in cur_batch]
            pos2_batch = [tup[3] for tup in cur_batch]
            corret_ans_batch = [tup[4]for tup in cur_batch]

            if len(clean_batch)>1:
                clean_batch_list.append(torch.stack(clean_batch))
                corr_batch_list.append(torch.stack(corr_batch))
            else:
                clean_batch_list.append(clean_batch[0].unsqueeze(0))
                corr_batch_list.append(corr_batch[0].unsqueeze(0))

            pos1_batch_list.append(pos1_batch)
            pos2_batch_list.append(pos2_batch)
            correct_ans_batch_list.append(corret_ans_batch)
        #sort_by_size_clean[k] = torch.stack(v)


    return clean_batch_list, corr_batch_list, pos1_batch_list, pos2_batch_list, correct_ans_batch_list

    
def das_training(pos_i, layer_i, model, verb, trainset, evalset, base_outputs_batches, grad_steps=1, intervention_site='block_output', epochs =10):
    
    clean_batches,corr_batches, pos1_batches, pos2_batches, correct_ans_batches = trainset
    intervenable_config = get_das_interveneable_config(intervention_site, layer_i)
    n_int = len(intervenable_config.representations)
    
    print('number of intervention:{}'.format(n_int))
    intervenable = IntervenableModel(intervenable_config, model)
    intervenable.set_device(device)
    intervenable.disable_model_gradients()

    data, activations, eval_activations, stats = [], [], [], {}
    total_steps = len(clean_batches) * epochs
    print("total_steps:{}".format(total_steps))
    warm_up_steps = 0.1 * total_steps
    lr = 5e-3
    eval_steps=100
    # optimizer
    optimizer_params = []
    #for k, v in intervenable.interventions.items():
        #print(v)
    for k, v in intervenable.interventions.items():
        if isinstance(v, pv.LowRankRotatedSpaceIntervention):# or isinstance(v, PooledLowRankRotatedSpaceIntervention):
            optimizer_params.append({"params": v.rotate_layer.parameters()})
        elif isinstance(v, pv.BoundlessRotatedSpaceIntervention):
            optimizer_params.append({"params": v.rotate_layer.parameters()})
            optimizer_params.append({"params": v.intervention_boundaries, "lr": 1e-2})
    optimizer = torch.optim.Adam(optimizer_params, lr=lr)

    # scheduler
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warm_up_steps,
        num_training_steps=total_steps,
    )

    # temperature for boundless
    total_step = 0
    temperature_start = 50.0
    temperature_end = 0.1
    temperature_schedule = (
        torch.linspace(temperature_start, temperature_end, total_steps)
        .to(torch.bfloat16)
        .to(intervenable.get_device())
    )
    intervenable.set_temperature(temperature_schedule[total_step])

    # train
    #iterator = trainset * epochs
    clean_batches =   clean_batches * epochs
    corr_batches = corr_batches  * epochs
    pos1_batches = pos1_batches * epochs 
    pos2_batches = pos2_batches * epochs
    correct_ans_batches = correct_ans_batches * epochs
    
    total_loss = torch.tensor(0.0).to(intervenable.get_device())
    step = -1
                                     
    for cl_b, cr_b,pos1_b,_,correct_ans_list in zip(clean_batches,corr_batches, pos1_batches, pos2_batches, correct_ans_batches):
     #for step, batch in enumerate(iterator):
        step+=1
        print(step)
        #pos1_src_base = [pos1_batches, pos1_batches]
        #print(pos1_b)
        pos = [[[pos_i + pos1] for pos1 in pos1_b]]
        pos1_src_base = [pos, pos]
        #print(len(pos))
        #print(len(pos[0]))
        
        bse = cl_b.to(device)
        src = cr_b.to(device)
        
        #print("training 326{} {}".format(bse.size(), src.size()))
        # inference
        pos_interv = pos1_src_base #[[[x[pos_i]] for x in y] for y in pos1_src_base]
        #print(pos_interv[0])
        '''
        base_outputs, counterfactual_outputs = intervenable(
            base={"input_ids":bse},
            sources=[None,{"input_ids":src}],
            unit_locations={"sources->base": ([None, pos_interv[1]], pos_interv)},
        )
        '''
        
        _, counterfactual_outputs = intervenable(
            base={"input_ids":bse},
            sources=[{"input_ids":src}],
            unit_locations={"sources->base": (pos_interv)},
        )
        
        ## store activations/labels for training non-causal methods
        #for batch_i in range(len(batch.pairs)):
            #for unit_i in range(base_outputs[-1][batch_i].shape[0]):
                #activation = base_outputs[-1][batch_i][unit_i].detach().cpu()
                #activations.append((activation, batch.base_types[batch_i]))

        # get last token logits
        #print(counterfactual_outputs.logits.size())
        logits = counterfactual_outputs.logits[:,-1] #get_last_token(counterfactual_outputs.logits, batch.base['attention_mask'])

        # loss and backprop
        loss = calculate_loss(logits, correct_ans_list)
        total_loss += loss

        # gradient accumulation
        if total_step % grad_steps == 0:

            # print stats
            stats["lr"] = scheduler.optimizer.param_groups[0]['lr']
            stats["loss"] = total_loss.item()
            for k, v in intervenable.interventions.items():
                if isinstance(v, pv.BoundlessRotatedSpaceIntervention):
                    stats["bound"] = v[0].intervention_boundaries.sum() * v[0].embed_dim

            # backward
            if not (grad_steps > 1 and total_step == 0):
                total_loss.backward()
                total_loss = torch.tensor(0.0).to(intervenable.get_device())
                optimizer.step()
                scheduler.step()
                intervenable.set_zero_grad()
                intervenable.set_temperature(temperature_schedule[total_step])

        # eval
        if (step % eval_steps == 0 or step == total_steps - 1) and step != 0:
            more_data, summary, eval_activation = eval(intervenable, evalset,  base_outputs_batches, layer_i, pos_i, strategy)
            if eval_activations == []:
                eval_activations = eval_activation
            stats.update(summary)
            print(step, stats)
            data.extend(augment_data(more_data, {"method": das_label, "step": step}))

        total_step += 1
        torch.cuda.empty_cache()

     # === Modified ===
    # save model
    subfolder = f"pos_{pos_i}_layer_{layer_i}"
    #model_id = model_id.split("/")[-1]
    intervenable.save(f"intervention_models/llama/{verb}/{subfolder}/")
    # === End modified ===
    
    diff_vector = None
    for k, v in intervenable.interventions.items():
        if isinstance(v, pv.LowRankRotatedSpaceIntervention) or isinstance(v, PooledLowRankRotatedSpaceIntervention):
            diff_vector = v.rotate_layer.weight.detach().detach().cpu().tolist()
            break
    intervenable._cleanup_states()
    
    # === Modified ===
    # free memory
    del intervenable.model
    intervenable.model = None
    torch.cuda.empty_cache()
    # === End modified ===
    return intervenable, data, activations, eval_activations, diff_vector


def experiment_loop():
    total_data = []
    diff_vectors = []
    grad_steps = 1
    
    NOW = datetime.datetime.now().strftime("%Y%m%d%H%M%S%f")
    
    train_filepath = 'sentence_pairs_with_not_130_more.json' #'sentences_negative_verb.json' #'sentence_pairs_with_not.json' #
    train_data = read_data_file(filepath=train_filepath)

    val_filepath = 'sentence_pairs_with_not.json' #'sentences_negative_verb.json' #'sentence_pairs_with_not.json' #
    val_data = read_data_file(filepath=val_filepath)
    verb='normal'
    if 'negative_verb' in train_filepath:
        verb = 'Neg'
    model_id = "/srv/data1/abhidipbhatt/models/llama/Meta-Llama-3-8B-Instruct"
    tokenizer_llama = AutoTokenizer.from_pretrained(model_id)
   
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16)
    model = model.to(device)

    max_batch_size = 5
    
    model.eval()
    trainset = get_organized_data_all(train_data,tokenizer_llama, verb, max_batch_size)
    evalset = get_organized_data_all(val_data,tokenizer_llama, verb, max_batch_size)
    print("model loaded")
    print("data reading done")

    base_outputs_batches = run_example_uninf_model(evalset, model)

    intervention_site='block_output'
    
    for pos_i in range(6):
        for layer_i in range(32):
            _, data,_,_, diff_vector = das_training(pos_i, layer_i, model, verb, trainset, evalset, base_outputs_batches, intervention_site=intervention_site)
            diff_vectors.append({"method": "das","layer": layer_i, "pos": pos_i, "vec": diff_vector})
            total_data.extend(augment_data(data, {"layer": layer_i, "pos": pos_i}))

    filedump = {
        "metadata": {
            "model": model_id,
            #"dataset": dataset,
            "verb":verb,
            #"steps": steps,
            #"eval_steps": eval_steps,
            "grad_steps": grad_steps,
            "batch_size": batch_size,
            "intervention_site": intervention_site,
            #"strategy": strategy,
            "lr": lr,
            #"span_names": data_source.span_names,
            #"manipulate": manipulate,
        },
        "data": total_data,
        "vec": diff_vectors,
    }
    log_file = 'trash.json'
    print(f"logging to {log_file}")
    with open(log_file, "w") as f:
        json.dump(filedump, f)
            
    

def calculate_loss(logits: torch.tensor, label: torch.tensor) -> torch.tensor:
    """Calculate cross entropy between logits and a single target label (can be batched)"""
    shift_logits = logits.contiguous()
    label_tensor = torch.tensor(label, dtype=torch.long)
    #print(label_tensor)
    #print()
    #print("calculate_loss: logit size:{}".format(shift_logits.size()))
    #print("calculate_loss: label size:{}".format(label_tensor.size()))
    shift_labels = label_tensor.to(shift_logits.device)
    loss_fct = CrossEntropyLoss()
    loss = loss_fct(shift_logits, shift_labels)
    return loss

def augment_data(data: list[dict], information: dict) -> list[dict]:
    """Add information to a list of dicts."""
    for d in data:
        d.update(information)
    return data


@torch.no_grad()
def run_example_uninf_model(batches, model, logit=True, key=None, verb=""):
    base_outputs_batches = []
    clean_batches,corr_batches, pos1_batches, pos2_batches, correct_ans_batches = batches
    
    for cl_b, cr_b,_,_,correct_ans_list in zip( clean_batches,corr_batches, pos1_batches, pos2_batches, correct_ans_batches):
        bse = cl_b.to(device)
        src = cr_b.to(device)
        with torch.no_grad():
            res = model(bse, output_hidden_states=False)
        logits_base = res.logits.detach
        base_outputs_batches.append(logits_base)
        
    return base_outputs_batches
        

@torch.no_grad()
def eval(intervenable: pv.IntervenableModel, evalset, base_outputs_batches,
         layer_i: int, pos_i: int, strategy: str) -> tuple[list[dict], dict, list[tuple]]:
    """Evaluate an intervention on an evalset."""

    data, activations = [], []
    clean_batches,corr_batches, pos1_batches, pos2_batches, correct_ans_batches = evalset
    
    for cl_b, cr_b,pos1,_,correct_ans_list, base_outputs in zip( clean_batches,corr_batches, pos1_batches, pos2_batches, correct_ans_batches, base_outputs_batches):
     #for step, batch in enumerate(iterator):
        pos = [[[pos_i + pos1] for pos1 in pos1_b]]
        pos1_src_base = [pos, pos]
        #pos1_src_base = [pos1_batches, pos1_batches]
        cbse = cl_b.to(device)
        src = cr_b.to(device)

        # inference
        pos_interv = pos1_src_base
        
        _, counterfactual_outputs = intervenable(
            base={"input_ids":bse},
            sources=[{"input_ids":src}],
            unit_locations={"sources->base": (pos_interv)},
        )

        # store activations/labels for training non-causal methods
        for batch_i in range(len(batch.pairs)):
            for unit_i in range(base_outputs[-1][batch_i].shape[0]):
                activation = base_outputs[-1][batch_i][unit_i].detach().cpu()
                activations.append((activation, batch.base_types[batch_i]))

        # get last token probs
        logits = counterfactual_outputs.logits[:,-1]#get_last_token(counterfactual_outputs.logits, batch.base['attention_mask'])
        probs = logits.log_softmax(dim=-1)
        base_logits = base_outputs[:,-1]#, batch.base['attention_mask'])
        base_probs = base_logits.log_softmax(dim=-1)
        loss = calculate_loss(logits, correct_ans_list)

        # get probs
        for batch_i in range(len(correct_ans_list)):
            src_label = correct_ans_list[batch_i]
            
            base_label = 481+47028 - src_label
            # riia = 1 if logits[batch_i][src_label].item() > logits[batch_i][base_label].item() else 0
            # odds_ratio = (base_probs[batch_i][base_label] - base_probs[batch_i][src_label]) + (probs[batch_i][src_label] - probs[batch_i][base_label])

            # store stats
            data.append({
                "src_label": src_label,
                "base_label": base_label,
                "loss": loss.item(),
                "p_base": probs[batch_i][base_label].item(),
                "p_src": probs[batch_i][src_label].item(),
                "base_p_base": base_probs[batch_i][base_label].item(),
                "base_p_src": base_probs[batch_i][src_label].item(),
                "layer": layer_i,
                "pos": pos_i
            })

    # summary metrics
    summary = {
        "iia": sum([d['p_src'] > d['p_base'] for d in data]) / len(data),
        "iia-flip": sum([d['p_src'] > d['p_base'] for d in data if d['base_p_base'] > d['base_p_src']]) / len(data),
        "odds_ratio": sum([d['base_p_base'] - d['base_p_src'] + d['p_src'] - d['p_base'] for d in data]) / len(data),
        "eval_loss": sum([d['loss'] for d in data]) / len(data),
    }

    # update iterator
    return data, summary, activations

if __name__ == "__main__":
    experiment_loop()
        