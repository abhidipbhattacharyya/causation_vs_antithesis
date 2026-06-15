import os
import json
import pyvene as pv
import torch
from pyvene import embed_to_distrib, top_vals, format_token
from pyvene import (
    IntervenableModel,
    VanillaIntervention, Intervention,
    RepresentationConfig,
    IntervenableConfig,
    ConstantSourceIntervention,
    LocalistRepresentationIntervention
)
import pandas as pd
from plotnine import (
    ggplot,
    geom_tile,
    aes,
    facet_wrap,
    theme,
    element_text,
    geom_bar,
    geom_point,
    geom_hline,
    geom_line,geom_smooth,
    scale_y_log10,scale_x_continuous,scale_color_manual,
    xlab, ylab, ylim,labs,
    scale_y_discrete, scale_y_continuous, ggsave
)
from constant import *

import spacy
loc_str = {1:'so_or_yet',2:'last'}
nlp = spacy.load("en_core_web_sm") 

def get_count(tuple_list):
    length = len(tuple_list)
    able_count = sum(1 for tup in tuple_list if tup[0] > 0)
    unable_count = length - able_count
    return able_count, unable_count

def get_accuracy(so_list, yet_list, notso_list, notyet_list, verb=''):
    so_able, so_unable = get_count(so_list)
    yet_able, yet_unable = get_count(yet_list)
    notso_able, notso_unable = get_count(notso_list)
    notyet_able, notyet_unable = get_count(notyet_list)
    
    if verb=='Neg':
        print('Neg verb')
        so_correct = so_unable
        so_incorrect = so_able
        
        yet_correct = yet_able
        yet_incorrect = yet_unable
        
        notso_correct = notso_able
        notso_incorrect = notso_unable
        
        notyet_correct = notyet_unable
        notyet_incorrect = notyet_able

        var_1 = 'unable'
        var_2 = 'able'
    else:
        print("regular verb")
        so_correct = so_able
        so_incorrect = so_unable
        
        yet_correct = yet_unable
        yet_incorrect = yet_able
        
        notso_correct = notso_unable
        notso_incorrect = notso_able
        
        notyet_correct = notyet_able
        notyet_incorrect = notyet_unable

        var_1 = 'able'
        var_2 = 'unable'

    precision = {}
    #precision['overall_precision'] = (so_correct+notyet_correct+yet_correct+ notso_correct)/(so_correct+yet_incorrect+notso_incorrect+notyet_correct+so_incorrect+yet_correct+ notso_correct+notyet_incorrect)
    precision[f'overall_precision_{var_1}'] = (so_correct+notyet_correct)/(so_correct+yet_incorrect+notso_incorrect+notyet_correct)
    precision[f'overall_precision_{var_2}'] = (yet_correct+ notso_correct)/(so_incorrect+yet_correct+ notso_correct+notyet_incorrect)

    precision[f'precision_wo_not_{var_1}'] = so_correct/(so_correct+yet_incorrect)
    precision[f'precision_wo_not_{var_2}'] = yet_correct/(so_incorrect+yet_correct)

    precision[f'precision_not_{var_1}'] =  notyet_correct/(notyet_correct+notso_incorrect)
    precision[f'precision_not_{var_2}'] = notso_correct/(notso_correct+notyet_incorrect)


    recall = {}
    #recall['overall_recall'] = (so_correct+notyet_correct+yet_correct+ notso_correct)/
    recall[f'overall_recall_{var_1}'] = (so_correct+notyet_correct)/(so_correct+so_incorrect+notyet_incorrect+notyet_correct)
    recall[f'overall_recall_{var_2}'] = (yet_correct+ notso_correct)/(yet_incorrect+yet_correct+ notso_correct+notso_incorrect)

    recall[f'recall_wo_not_{var_1}'] = so_correct/(so_correct+so_incorrect)
    recall[f'recall_wo_not_{var_2}'] = yet_correct/(yet_incorrect+yet_correct)

    recall[f'recall_not_{var_1}'] =  notyet_correct/(notyet_correct+notyet_incorrect)
    recall[f'recall_not_{var_2}'] = notso_correct/(notso_correct+notso_incorrect)

    total_correct = so_correct+yet_correct+notso_correct+notyet_correct
    total_len = len(so_list)+len(yet_list)+len(notso_list)+len(notyet_list)
    accs = [total_correct/total_len, so_correct/len(so_list), yet_correct/len(yet_list), notso_correct/len(notso_list), notyet_correct/len(notyet_list)]

    
    #recall = []
    #precision = []

    return accs, precision, recall

def get_correct_indices(logits, correct_ans):
    if correct_ans =='able':
        pos = [i for i, l in enumerate(logits) if l[0]>0]
    elif correct_ans =='unable':
        pos = [i for i, l in enumerate(logits) if l[0]<0]

    return set(pos)
    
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



def rindex(lst, sk):
    for index, item in enumerate(reversed(lst)):
        if item == sk:
            return len(lst) - index - 1


def read_data_file(filepath="sentence_pairs.json"):
    with open(filepath,'r') as f:
        data = json.load(f)
    if 'negative_verb' not in filepath:
        print("reading normal verb file")
        for d_i,d in enumerate(data):
            #print(d_i)
            d['so']= d['so'].replace(' able', ' ___')
            d['so_ans'] = 'able'
            
            d['yet'] = d['yet'].replace(' unable',' ___')
            d['yet_ans'] = 'unable'
            
            d['notso']= d['notso'].replace(' unable', ' ___')
            d['notso_ans']= 'unable'
            
            d['notyet']= d['notyet'].replace(' able', ' ___')
            d['notyet_ans'] = 'able'
            
            data[d_i]=d
    else:
        print("reading neg verb file")
        for d_i,d in enumerate(data):
            #print(d_i)
            d['so']= d['so'].replace(' unable', ' ___')
            d['so_ans']= 'unable'
            
            d['yet'] = d['yet'].replace(' able',' ___')
            d['yet_ans'] = 'able'
            
            d['notso']= d['notso'].replace(' able', ' ___')
            d['notso_ans'] = 'able'
            
            d['notyet']= d['notyet'].replace(' unable', ' ___')
            d['notyet_ans'] = 'unable'
            
            data[d_i]=d
        
    return data

def vocab_projection(activations, llama):
    with torch.no_grad():
        logits = llama.lm_head(activations)
        #print(logits.size())
        logits[0][-1].detach().cpu()
    return logits

def get_collection_config_all(start=10, end=15, component="block_output"):
    representations= [RepresentationConfig(
            i,
            component,
        ) for i in  range(start, end)]
    
    pv_config = pv.IntervenableConfig(
        representations=representations,
        intervention_types=[pv.CollectIntervention]*(end-start)
    )
    return pv_config
    
def get_intervenable_config_llama_lw(layer, component, window=10, num_layers=32):
    #component =  f"model.layers[{layer}].self_attn.o_proj.output"
    start = max(0, layer - window // 2)
    end = min(num_layers, layer - (-window // 2))
    
    pv_config = pv.IntervenableConfig(
        representations= [RepresentationConfig(
            i,
            component,
        ) for i in  range(start, end)],
      intervention_types=[pv.VanillaIntervention]*(end-start)
    )
    return pv_config


def get_intervenable_config_llama_with_restore(layer, last_layer, component="attention_output"):
    #component =  f"model.layers[{layer}].self_attn.o_proj.output"
   
    intervening_component =[{"layer": layer, "component": component, "group_key": 0}]

    restoring_components = []
    
    if not component.startswith("mlp_"):
        restoring_components += [
            {"layer": layer, "component": "mlp_output", "group_key": 1}]
    for i in range(layer+1, last_layer):
        restoring_components += [
            {"layer": i, "component": "attention_output", "group_key": 1},
            {"layer": i, "component": "mlp_output", "group_key": 1}
        ]
    
    intervenable_config = pv.IntervenableConfig(
        intervening_component + restoring_components)
    return intervenable_config, 1, len(restoring_components)
    
def get_das_interveneable_config(intervention_site, layer_i):
    # DAS intervention
    intervenable_config = pv.IntervenableConfig([
        {
            "layer": layer_i,
            "component": intervention_site,
            "intervention_type": pv.LowRankRotatedSpaceIntervention,
            "low_rank_dimension": 1
        }
    ])
    
    return intervenable_config
            

def get_intervenable_config_llama_with_restore_window(layer, num_layers, window=4, component="attention_output"):
    #component =  f"model.layers[{layer}].self_attn.o_proj.output"
   
    intervening_component =[{"layer": i, "component": component, "group_key": 0} for i in  range(start, end)]

    restoring_components = []
    start = max(0, layer - window // 2)
    end = min(num_layers, layer - (-window // 2))
    
    if not component.startswith("mlp_"):
        restoring_components += [
            {"layer": layer, "component": "mlp_output", "group_key": 1}]
        
    for i in range(end+1, num_layers):
        restoring_components += [
            {"layer": i, "component": "attention_output", "group_key": 1},
            {"layer": i, "component": "mlp_output", "group_key": 1}
        ]
    
    intervenable_config = pv.IntervenableConfig(
        intervening_component + restoring_components)
    return intervenable_config, len(intervening_component), len(restoring_components)
    
    

def get_interven_vector_config_llama_lw(layer, source_representation, component="mlp_activation", window=10, num_layers=32):
    #component =  f"model.layers[{layer}].self_attn.o_proj.output"
    source_representation = source_representation #torch.zeros(gpt2.config.n_embd
    start = max(0, layer - window // 2)
    end = min(num_layers, layer - (-window // 2))
    
    pv_config = pv.IntervenableConfig(
        representations= [
            {
                "layer":i,
                "component":component,
                "source_representation": source_representation
            } for i in  range(start, end)],
      intervention_types=[pv.VanillaIntervention]*(end-start)
    )
    return pv_config

def path_patching_config(
    layer, last_layer, 
    component="head_attention_value_output", unit="h.pos"
):
    intervening_component = [
        {"layer": layer, "component": component, "unit": unit, "group_key": 0}]
    restoring_components = []
    
    if not component.startswith("mlp_"):
        restoring_components += [
            {"layer": layer, "component": "mlp_output", "group_key": 1}]
    for i in range(layer+1, last_layer):
        restoring_components += [
            {"layer": i, "component": "attention_output", "group_key": 1},
            {"layer": i, "component": "mlp_output", "group_key": 1}
        ]
    
    intervenable_config = pv.IntervenableConfig(
        intervening_component + restoring_components)
    return intervenable_config, len(restoring_components)

def get_collection_config_all(start=10, end=15, component="block_output"):
    representations= [RepresentationConfig(
            i,
            component,
        ) for i in  range(start, end)]
    
    pv_config = pv.IntervenableConfig(
        representations=representations,
        intervention_types=[pv.CollectIntervention]*(end-start)
    )
    return pv_config  
    
def get_average_over_examples(df, loc=1):
    df["layer"] = df["layer"].astype(int)
    df["pos"] = df["pos"].astype(int)
    df["logit_diff"]=df["logit_diff"].astype(float)
    df["unable_prob"] = df["unable_prob"].astype(float)
    df["able_prob"] = df["able_prob"].astype(float)
    df["loc"] = df["loc"].astype(int)
    #loc =loc
    loc_str = {1:'so/yet',2:'last'}
    df_by_loc=None
    for layer_i in range(32):
        selected_rows = df[(df["loc"]==loc) & (df["layer"]==layer_i)]
        subset_selected_rows = selected_rows[["logit_diff","unable_prob", "able_prob","normalized_ldiff"]]
        column_means = subset_selected_rows.mean(axis=0)
        column_means["layer"]=int(layer_i)
        column_means["loc"] = int(loc)
        column_means = column_means.to_frame().T
        #print(column_means)
        #print("-----")
        column_means["loc"] = column_means["loc"].astype(int)
        column_means["layer"]= column_means["layer"].astype(int)
    
        if df_by_loc is not None:
            df_by_loc = pd.concat([df_by_loc, column_means], ignore_index=True)
        else:
            df_by_loc = column_means
    return df_by_loc

def get_average_over_examples_head(df, l1=6,l2=20, loc=1):
    df["layer"] = df["layer"].astype(int)
    df["pos"] = df["pos"].astype(int)
    df["logit_diff"]=df["logit_diff"].astype(float)
    df["unable_prob"] = df["unable_prob"].astype(float)
    df["able_prob"] = df["able_prob"].astype(float)
    df["loc"] = df["loc"].astype(int)
    df["head"] = df["head"].astype(int)
    #loc =loc
    loc_str = {1:'so/yet',2:'last'}
    df_by_loc=None
    for layer_i in range(l1,l2):
        for head_i in range(32):
            selected_rows = df[(df["loc"]==loc) & (df["layer"]==layer_i) & (df["head"]==head_i)]
            subset_selected_rows = selected_rows[["logit_diff","unable_prob", "able_prob", "normalized_ldiff_nanda", "normalized_ldiff_ioi"]]
            column_means = subset_selected_rows.mean(axis=0)
            column_means["layer"]=int(layer_i)
            column_means["head"] = int(head_i)
            column_means["loc"] = int(loc)
            column_means = column_means.to_frame().T
        #print(column_means)
        #print("-----")
            column_means["loc"] = column_means["loc"].astype(int)
            column_means["layer"]= column_means["layer"].astype(int)
            column_means["head"] =column_means["head"].astype(int)
    
            if df_by_loc is not None:
                df_by_loc = pd.concat([df_by_loc, column_means], ignore_index=True)
            else:
                df_by_loc = column_means
    return df_by_loc

def plot_function_df(df, title):
   
    df["layer"] = df["layer"].astype(int)
    df["loc"] = df["loc"].astype(int)
    df["logit_diff"]=df["logit_diff"].astype(float)
    df["unable_prob"] = df["unable_prob"].astype(float)
    df["able_prob"] = df["able_prob"].astype(float)

    selected_rows = df
    df_long = selected_rows.melt(id_vars='layer', value_vars=['unable_prob', 'able_prob'], var_name='probability', value_name='prob')
    plot = (
        ggplot(df_long, aes(x='layer', y='prob', color='probability'))
        + geom_line()+geom_point()
        #+  geom_smooth(method='loess', se=True, level=0.95, alpha=0.2)
        #+ geom_point(aes(y='able_prob'), color='red')
        + labs(title=title, y='Probability', x='Layer')
        + scale_x_continuous(breaks=range(df_long['layer'].min(), df_long['layer'].max() + 1))
        
        + theme(figure_size=(10, 4))
        + scale_color_manual(
            name="next token prob",
            values={'unable_prob': 'red', 'able_prob': 'green'}
        )
    )
    return plot

def save_plot(plot, img_save_path, **kwargs):
    #title=f'intervention at {stream} with {w_size} token loc:{loc_str[loc]}' 
    
    #img_save_path = 'images/exp_so_to_yet_basic/'
    if not os.path.exists(img_save_path):
        os.mkdir(img_save_path)

    imname = ''
    if 'stream' in kwargs:
        imname = imname+kwargs['stream']
    if 'w_size' in  kwargs:
        imname = imname+'_'+ str(kwargs['w_size'])
    if 'loc' in kwargs:
        imname = imname+'_'+ str(kwargs['loc'])
        
    imname = os.path.join(img_save_path, imname+'.png')
    
    plot.save(imname)#, width=8, height=6, units="in", dpi=300)
    print(f'image saved at{imname}')


def get_logit_direction(llama, correrct_ans_s, correrct_ans_b, index_map=None):
    if not index_map:
        index_map = index_map_llama
    
    #correrct_ans_s, correrct_ans_b = get_correct_answers(verb, source, base)
    with torch.no_grad():
        weights = llama.lm_head.weight
        base_ind = index_map[correrct_ans_b]
        base_vector = weights[base_ind]
        
        source_ind = index_map[correrct_ans_s]
        source_vector = weights[source_ind]
        #print(logits.size())
        
    return source_vector - base_vector


    
def get_correct_answers(verb, source, base):
    correrct_ans_s = ''
    correrct_ans_b= ''
    if verb=="Neg":
        if source ==None:
            correrct_ans_s = ''
        elif source =='so':
            correrct_ans_s='unable'
        elif source =='notso':
            correrct_ans_s='able'
        elif source =='yet':
            correrct_ans_s='able'
        elif source =='notyet':
            correrct_ans_s='unable'

        if base ==None:
            correrct_ans_b= ''
        elif base =='so':
            correrct_ans_b='unable'
        elif base =='notso':
            correrct_ans_b='able'
        elif base =='yet':
            correrct_ans_b='able'
        elif base =='notyet':
            correrct_ans_b='unable'
    else:
        if source ==None:
            correrct_ans_s = ''
        elif source =='so':
            correrct_ans_s='able'
        elif source =='notso':
            correrct_ans_s='unable'
        elif source =='yet':
            correrct_ans_s='unable'
        elif source =='notyet':
            correrct_ans_s='able'

        if base ==None:
            correrct_ans_b= ''
        elif base =='so':
            correrct_ans_b='able'
        elif base =='notso':
            correrct_ans_b='unable'
        elif base =='yet':
            correrct_ans_b='unable'
        elif base =='notyet':
            correrct_ans_b='able'
            
    return correrct_ans_s, correrct_ans_b

## TAKEN FROM https://github.com/duykhuongnguyen/MAT-Steer/blob/main/get_activations/get_activations.py
def wrapper(intervener):
    def wrapped(*args, **kwargs):
        return intervener(*args, **kwargs)
    return wrapped

class Collector():
    collect_state = True
    collect_action = False  
    def __init__(self, multiplier, head):
        self.head = head
        self.states = []
        self.actions = []
    def reset(self):
        self.states = []
        self.actions = []
    def __call__(self, b, s): 
        #print('==original b ========{}'.format(b.size()))
        #print('==saving b[0, -1]====={}'.format(b[0,-1].size()))
        if self.head == -1:
            #self.states.append(b[0,-1].detach().clone())  # original b is (batch_size, seq_len, #key_value_heads x D_head). Here saving the last token
            #print('==storng b[0] ========{}'.format(b[0].size()))
            self.states.append(b[0].detach().clone()) 
        else:
            sz1 = b.size(1)
            #self.states.append(b[0,-1].reshape(32, -1)[self.head].detach().clone())  # original b is (batch_size, seq_len, #key_value_heads x D_head)
            self.states.append(b[0].view(sz1, 32, -1)[self.head].detach().clone()) 
        return b




def get_attention_head_activation_config(num_hidden_layers):
    collectors = []
    pv_config = []
    for layer in range(num_hidden_layers): 
        collector = Collector(multiplier=0, head=-1) #head=-1 to collect all head activations, multiplier doens't matter
        collectors.append(collector)
        pv_config.append({
            "component": f"model.layers[{layer}].self_attn.o_proj.input",
            "intervention": wrapper(collector),
        })
    return pv_config, collectors

def get_llama_activations_pyvene(collected_model, collectors, prompt, pos=-1):
    with torch.no_grad():
        prompt = prompt
        output = collected_model({"input_ids": prompt, "output_hidden_states": True})[1]
    hidden_states = output.hidden_states
    hidden_states = torch.stack(hidden_states, dim = 0).squeeze()
    #print('=========={}'.format(hidden_states.size()))
    if hidden_states.dtype == torch.bfloat16:
        hidden_states = hidden_states.to(torch.float16)
    hidden_states = hidden_states.detach().cpu().numpy()
    head_wise_hidden_states = []
    for collector in collectors:
        if collector.collect_state:
            states_per_gen = torch.stack(collector.states, axis=0)
            if states_per_gen.dtype == torch.bfloat16:
                states_per_gen = states_per_gen.to(torch.float16)
            #print(states_per_gen.size())
            states_per_gen = states_per_gen[0,pos].cpu().numpy()
            head_wise_hidden_states.append(states_per_gen)
        else:
            head_wise_hidden_states.append(None)
        collector.reset()
    mlp_wise_hidden_states = []
    head_wise_hidden_states = torch.stack([torch.tensor(h) for h in head_wise_hidden_states], dim=0).squeeze().numpy()
    return hidden_states, head_wise_hidden_states, mlp_wise_hidden_states


class MLPCollector():
    collect_state = True
    collect_action = False  
    def __init__(self, multiplier):
        self.states = []
        self.actions = []
    def reset(self):
        self.states = []
        self.actions = []
    def __call__(self, b, s): 
        #print('==original b ========{}'.format(b.size()))
        #print('==saving b[0, -1]====={}'.format(b[0,-1].size()))
        
            #print('==storng b[0] ========{}'.format(b[0].size()))
        self.states.append(b[0].detach().clone()) 

        return b
        
def get_attention_MLP_activation_config(num_hidden_layers):
    collectors = []
    pv_config = []
    for layer in range(num_hidden_layers): 
        collector = MLPCollector(multiplier=0) #head=-1 to collect all head activations, multiplier doens't matter
        collectors.append(collector)
        pv_config.append({
            "component": f"model.layers[{layer}].mlp.output",
            "intervention": wrapper(collector),
        })
    return pv_config, collectors

def get_llama_MLP_activations_pyvene(collected_model, collectors, prompt, pos=-1):
    with torch.no_grad():
        prompt = prompt
        output = collected_model({"input_ids": prompt, "output_hidden_states": True})[1]
    hidden_states = output.hidden_states
    hidden_states = torch.stack(hidden_states, dim = 0).squeeze()
    #print('=========={}'.format(hidden_states.size()))
    if hidden_states.dtype == torch.bfloat16:
        hidden_states = hidden_states.to(torch.float16)
    hidden_states = hidden_states.detach().cpu().numpy()
    mlp_wise_hidden_states = []
    for collector in collectors:
        if collector.collect_state:
            states_per_gen = torch.stack(collector.states, axis=0)
            if states_per_gen.dtype == torch.bfloat16:
                states_per_gen = states_per_gen.to(torch.float16)
            #print(states_per_gen.size())
            states_per_gen = states_per_gen[0,pos].cpu().numpy()
            mlp_wise_hidden_states.append(states_per_gen)
        else:
            mlp_wise_hidden_states.append(None)
        collector.reset()
    #mlp_wise_hidden_states = []
    mlp_wise_hidden_states = torch.stack([torch.tensor(h) for h in  mlp_wise_hidden_states], dim=0).squeeze().numpy()
    return mlp_wise_hidden_states