# Chạy trên máy tính, trong thư mục app:  python tai-model.py
import json, os, urllib.request
HF = 'https://huggingface.co/tsdocode/trada-tts/resolve/main/'
def get(p):
    dst = os.path.join('trada', 'model', p)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    print('Đang tải', p)
    urllib.request.urlretrieve(HF + p, dst)
    return dst
cfg = json.load(open(get('config.json'), encoding='utf-8'))
q = (cfg.get('int8') or {}).get('onnx') or {}
for n in ['enc', 'cfm2' if cfg.get('fast') else 'cfm', 'dec']:
    get(q.get(n) or f'onnx/{n}.onnx')
print('Xong. Đưa cả thư mục trada/model lên nơi đặt app.')
