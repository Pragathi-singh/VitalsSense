import requests
fp = r'c:/Users/praga/Desktop/final_vital/graphs/signal_processing/subject10_w0_raw_waveform.png'
files = {'file': open(fp,'rb')}
headers = {'Origin': 'http://localhost:3003'}
try:
    r = requests.post('http://localhost:8000/api/predict?session_id=test_session&frame_index=0', files=files, headers=headers, timeout=15)
    print('STATUS', r.status_code)
    print('ACAO', r.headers.get('access-control-allow-origin'))
    print('TEXT', r.text[:2000])
except Exception as e:
    print('ERROR', e)
