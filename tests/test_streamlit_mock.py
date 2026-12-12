"""Interface path smoke test without a browser installation."""
from __future__ import annotations
import runpy
import sys
from types import ModuleType
from pathlib import Path

class Widget:
    def __enter__(self): return self
    def __exit__(self,*args): return False
    def __getattr__(self,name):
        if name=="selectbox": return lambda title,options,*args,**kwargs:options[kwargs.get("index",0)]
        if name=="number_input": return lambda title,*args,**kwargs:kwargs["value"]
        return lambda *args,**kwargs: None

class StreamlitStub(ModuleType):
    def __init__(self,clicked=False):
        super().__init__('streamlit')
        self.sidebar=Widget()
        self.session_state={}
        self.clicked=clicked
    def __getattr__(self,name):
        if name in {'columns','tabs'}:
            return lambda n,*args,**kwargs:[Widget() for _ in range(n if isinstance(n,int) else len(n))]
        if name=='expander': return lambda *args,**kwargs:Widget()
        if name=='slider': return lambda title,minimum,maximum,value,*args,**kwargs:value
        if name=='selectbox': return lambda title,options,*args,**kwargs:options[kwargs.get('index',0)]
        if name=='number_input': return lambda title,*args,**kwargs:kwargs['value']
        if name=='button': return lambda *args,**kwargs:self.clicked
        if name=='download_button':return lambda *args,**kwargs:True
        return lambda *args,**kwargs:None

def test_renders_default_and_computed_results(monkeypatch):
    root=Path(__file__).resolve().parents[1]
    for clicked in (False,True):
        stub=StreamlitStub(clicked)
        monkeypatch.setitem(sys.modules,'streamlit',stub)
        runpy.run_path(str(root/'streamlit_app.py'),run_name='arf_test')
        if clicked:
            assert stub.session_state['transport_result']['mass_balance_error']<1e-8
            assert stub.session_state['scenario_result']['draws']==500
