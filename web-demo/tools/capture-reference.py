import os,subprocess,sys,gzip,json,collections
from pathlib import Path
base=Path(__file__).parent
runout=Path(os.environ.get('FLAP_CAPTURE_OUTPUT', base / 'recordings'))
runout.mkdir(exist_ok=True)
env=os.environ|{'EGL_PLATFORM':'surfaceless','LIBGL_ALWAYS_SOFTWARE':'1','MESA_SHADER_CACHE_DISABLE':'true'}
p=subprocess.Popen(['./flappy_env_server','--ticks','1'],cwd=Path(os.environ.get('FLAP_SERVER_DIR', base / 'build')),env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
assert p.stdout.readline().startswith(b'READY 42 42 1')
def send(cmd):
    p.stdin.write((cmd+'\n').encode());p.stdin.flush()
    h=p.stdout.readline().decode().split()
    assert h[:1]==['OK'], h
    frame=p.stdout.read(int(h[-1]))
    assert len(frame)==1764
    return frame,float(h[5]),h[7]=='1',int(h[8])
def run(seed, offset, cap=3000):
    frame,_,alive,score=send('RESET '+str(seed))
    frames=[frame]
    stack=collections.deque([0]*5,maxlen=5)
    decisions=[]
    lastflap=-16
    lastbird=21
    for tick in range(0,cap,4):
        stack.append(tick)
        bird=[i for i,v in enumerate(frame) if v==125]
        bx=sum(i%42 for i in bird)/len(bird) if bird else 9
        by=sum(i//42 for i in bird)/len(bird) if bird else lastbird
        lastbird=by
        cols=[]
        for x in range(max(0,int(bx)-1),42):
            ys=[y for y in range(42) if frame[y*42+x]==255]
            if ys:
                # Find outer contiguous upper/lower solids and the gap in between.
                hi=0
                while hi<42 and frame[hi*42+x]==255: hi+=1
                lo=41
                while lo>=0 and frame[lo*42+x]==255: lo-=1
                if lo-hi>=3:
                    cols.append((x,(hi+lo)/2))
        target=cols[0][1] if cols else 21
        # A downward threshold below the gap center compensates for flap lift.
        action=int(by>=min(35,target+offset) and tick-lastflap>=12)
        if action: lastflap=tick
        total=0
        for j in range(4):
            frame,r,alive,score=send('STEP '+str(action if j==0 else 0))
            frames.append(frame)
            total+=r
            if not alive: break
        decisions.append(dict(tick=tick,action=action,reward=total,score=score,alive=alive,stack=list(stack)))
        if not alive: break
    return frames,decisions,score
def save(id,title,seed,offset):
    frames,decisions,score=run(seed,offset)
    framefile=f'{id}.bin.gz'
    (runout/framefile).write_bytes(gzip.compress(b''.join(frames),mtime=0))
    manifest=dict(id=id,title=title,source="reference-controller",seed=seed,fps=60,width=42,height=42,frameCount=len(frames),score=score,frames=framefile,decisions=decisions,controller={"name":"Pixel-gap heuristic","thresholdOffsetPixels":offset},terminated=not decisions[-1]['alive'])
    (runout/f'{id}.json').write_text(json.dumps(manifest,separators=(',',':'))+'\n')
    print(id,len(frames),score)
if len(sys.argv)>1:
    save('run-1','Seeded reference run 1',int(sys.argv[1]),float(sys.argv[2]))
    save('run-2','Seeded reference run 2',int(sys.argv[3]),float(sys.argv[4]))
else:
    for seed in range(1,21):
        for off in (2,3,4):
            fs,ds,s=run(seed,off,cap=1800)
            print(seed,off,len(fs),s,flush=True)
p.stdin.write(b'QUIT\n');p.stdin.flush()
assert p.stdout.readline()==b'OK CLOSE\n'
status=p.wait()
if status==-11:
    print('Known headless EGL teardown issue after server acknowledged QUIT.',file=sys.stderr)
else:
    assert status==0,status
