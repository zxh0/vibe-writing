import numpy as np

# 资料库：几段关于本书内容的“私有资料”
docs = [
    "感知机由罗森布拉特在1957年提出，只有一层神经元。",
    "LSTM的遗忘门决定细胞状态里哪些旧的记忆要忘掉。",
    "Transformer用自注意力代替了循环神经网络。",
    "DeepSeek-V3用混合专家，每个词元只激活一部分参数。",
]

# 用字符的出现次数当作“嵌入向量”，真实系统用的是嵌入模型
chars = sorted(set("".join(docs)))
def embed(text):
    return np.array([text.count(c) for c in chars], dtype=float)

def cos_sim(vec_a, vec_b): # 第八章的余弦相似度
    return vec_a @ vec_b / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b))

def retrieve(question, k=1): # 检索：找出和问题最相似的k段资料
    vec_q = embed(question)
    scores = [cos_sim(vec_q, embed(d)) for d in docs]
    return [docs[i] for i in np.argsort(scores)[::-1][:k]]

question = "遗忘门有什么用？"
context = retrieve(question)
prompt = f"请根据下面的资料回答问题。\n资料：{context[0]}\n问题：{question}"
print(prompt)
