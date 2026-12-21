from fastapi import FastAPI
from fastapi.testclient import TestClient
import json, socket, threading, time
import pytest
from app import sim2real_routes as route

def app(tmp_path,monkeypatch):
    monkeypatch.setattr(route,'ROOT',tmp_path)
    class NoCommand:
        def call(*a,**k):raise AssertionError('no robot IPC allowed')
    api=FastAPI()
    api.include_router(route.sim2real_router(None,NoCommand()))
    return TestClient(api)

path='/api/sim2real/r3/status'
def test_r3_down(tmp_path,monkeypatch):
    c=app(tmp_path,monkeypatch)
    assert c.get(path).json()['online'] is False
    assert c.post(path).status_code==405

@pytest.mark.parametrize('age,enabled,ok', [(30,False,True),(3000,False,False),(1,True,False),(-3000,False,False)])
def test_r3_snapshots(tmp_path,monkeypatch,age,enabled,ok):
    c=app(tmp_path,monkeypatch)
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
        s.bind(str(tmp_path/'r3-view.sock'));s.listen(1);s.settimeout(2)
        def send():
            with s.accept()[0] as ch:
                state=dict(sampled_mono_ns=time.monotonic_ns()-age*1000000,mode='replay',online=True,
                           blocked=[],output_enabled=enabled,command='not for display')
                ch.sendall(json.dumps(state).encode()+b'\n')
        t=threading.Thread(target=send)
        t.start()
        data=c.get(path).json()
        t.join(2)
        assert data['online'] is ok and data['output_enabled'] is False and 'command' not in data
