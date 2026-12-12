from pathlib import Path

def case(i):
    buffer,thickness,sigma=[(.75,1,3),(.5,1.5,3),(.5,1,4)][i]
    start=.7+buffer; end=start+thickness
    source=Path(__file__).with_name('open_vector_refine.py').read_text().split("if __name__=='__main__':")[0]
    source=source.replace('L=2.2;',f'L={end};').replace('3j*max(x-1.2,0)',f'{sigma}j*max(x-{start},0)').replace('1+3j*(abs(x)>1.2)',f'1+{sigma}j*(abs(x)>{start})')
    ns={'__file__':str(Path(__file__).with_name('open_vector_refine.py'))}; exec(source,ns)
    result=ns['run'](round(2*end/.025),16); result.update(buffer=buffer,thickness=thickness,sigma=sigma); return result
