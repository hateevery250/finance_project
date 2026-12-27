# utils/text.py
import jieba

def jieba_tokenize(text):
    """TF-IDF 中文分词器，训练与回测共用，保证 pickle 可反序列化"""
    return jieba.lcut(str(text))
