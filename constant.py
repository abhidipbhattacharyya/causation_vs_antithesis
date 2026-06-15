system_prompt = """
You are an AI language model trained to choose between the words "able" and "unable" to complete a partially written sentence. Your decision should be based on the meaning of the sentence and its implied relationship, such as causation or contrast.

Carefully review the provided examples. Then, for each new sentence, output only the correct word: "able" or "unable".

Do not provide explanations. Do not output anything else.
""".strip()

index_map_llama = {'able':481,
                'Ġable':3025,
                'ĠAble':74950,
                'unable':47028,
                'Ġunable':12153,
                'Unable':17512,
                'ĠUnable':42544
    }

index_map_mistral = {'able':2358,
                'unable':9638,
    }