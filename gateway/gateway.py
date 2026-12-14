"""Qwen4 OpenAI-compatible unified gateway. No model calls at import. Zero content/AST blocking."""
import asyncio,json,os,re,time,uuid
from dataclasses import dataclass,field
import httpx
try:
    from .loop_guard import PathologicalLoopBreaker
except ImportError:
    from loop_guard import PathologicalLoopBreaker
CHAT='/v1/chat/completions';RESP='/v1/responses'
MODEL=os.getenv('DEFAULT_MODEL','Qwen4-35B-A3B-Heretic-NVFP4')
SUFFIX=[198,248069,198]
PRESETS=({'temperature':.7,'top_p':.80,'top_k':20,'min_p':0.,'presence_penalty':1.5,'repetition_penalty':1.},
         {'temperature':1.,'top_p':.95,'top_k':20,'min_p':0.,'presence_penalty':0.,'repetition_penalty':1.})
VIEWS=('','Work independently by inversion or verification. Keep the requested answer format.',
       'Derive independently from first principles and check the result. Keep the requested answer format.')

EFFORT_MAP={'minimal':'low','low':'low','medium':'high','high':'high','xhigh':'xhigh','max':'xhigh','persistent':'xhigh'}

def configure(body):
    b=dict(body);kw=dict(b.get('chat_template_kwargs') or {});r=dict(b.get('reasoning') or {})
    efforts=(b.get('reasoning_effort'),r.get('effort'),kw.get('reasoning_effort'))
    thinking=bool(kw.get('enable_thinking',True)) and not any(x in ('none','off') for x in efforts)
    deep=thinking and 'persistent' in efforts
    for k,v in PRESETS[thinking].items():b.setdefault(k,v)
    kw['enable_thinking']=thinking
    if not thinking:
        if 'reasoning_effort' in kw or any(x in ('none','off') for x in efforts):kw['reasoning_effort']='off'
    else:
        raw_eff=next((x for x in efforts if x),None)
        if raw_eff in EFFORT_MAP:kw['reasoning_effort']=EFFORT_MAP[raw_eff]
    b['chat_template_kwargs']=kw
    b.pop('reasoning_effort',None)
    if 'effort' in r:
        r.pop('effort');b.pop('reasoning',None)
        if r:b['reasoning']=r
    return b,deep,thinking

def normalize_native(body):
    kw=body.get('chat_template_kwargs') or {};r=body.get('reasoning') or {}
    efforts=(body.get('reasoning_effort'),r.get('effort'),kw.get('reasoning_effort'))
    if not any(efforts) and 'enable_thinking' not in kw:return None
    b,_,_=configure(body)
    return b

CONTEXT=int(os.getenv('GATEWAY_MAX_CONTEXT','262144'))
def boundary(caller,prompt_tokens):
    limit=min(caller if caller is not None else CONTEXT,CONTEXT-prompt_tokens)
    reserve=min(1024,max(64,limit//4))
    return limit,limit-reserve

def conclusion(text):
    # Never equate different programs merely because their last line agrees.
    s=text.strip()
    if '```' in s or any(line.startswith(('    ','\t')) for line in s.splitlines()):return s
    line=s.splitlines()[-1] if s else ''
    line=line.strip().replace('**','')
    match=re.fullmatch(r'(?:final(?: answer)?|answer|结论|答案|最终答案)\s*[:：]\s*(.+)',line,re.I)
    if match:return ' '.join(match[1].split())
    if re.fullmatch(r'[+-]?\d+(?:[./]\d+)?%?|[A-Z]',line):return line
    return ' '.join(s.replace('**','').split())

def messages(b):
    if 'messages' in b:return b['messages']
    items=b['input'];out=[]
    if b.get('instructions'):out.append(dict(role='system',content=b['instructions']))
    if isinstance(items,str):return out+[dict(role='user',content=items)]
    for item in items:
        v=item['content']
        if isinstance(v,list):v=''.join(t['text'] for t in v)
        out.append(dict(role=item['role'],content=v))
    return out

def chat_payload(b,view):
    msg=list(messages(b))
    if view:
        if msg[0]['role']=='system':msg[0]=dict(msg[0],content=msg[0]['content']+'\n'+VIEWS[view])
        else:msg.insert(0,dict(role='system',content=VIEWS[view]))
    opts={k:v for k,v in b.items() if k not in ('messages','input','instructions','reasoning','max_output_tokens','store','text','metadata','stream','stream_options','return_token_ids')}
    if 'max_output_tokens' in b:opts['max_completion_tokens']=b['max_output_tokens']
    if (b.get('reasoning') or {}).get('effort'):opts['reasoning_effort']=b['reasoning']['effort']
    if view and 'request_id' in opts:opts['request_id']+='-v'+str(view)
    return dict(opts,messages=msg,stream=True,stream_options={'include_usage':True},return_token_ids=True)

@dataclass
class Answer:
    parts:list=field(default_factory=list)
    finish:str='stop'
    inputs:int=0
    outputs:int=0
    def text(self,k):return ''.join(v for key,v in self.parts if key==k)
    @property
    def key(self):return conclusion(self.text('content')) if self.finish=='stop' else ''

async def frames(response):
    if not response.is_success:await response.aread();response.raise_for_status()
    async for line in response.aiter_lines():
        if not line.startswith('data:'):continue
        data=line[5:].strip()
        if data=='[DONE]':return
        obj=json.loads(data)
        if 'error' in obj:raise ValueError('upstream SSE error')
        yield obj
    raise ValueError('incomplete SSE')

async def generate(c,b,view,emit):
    body=chat_payload(b,view);out=Answer();ids=[];prefix=None;done=False;cut=False
    detector=PathologicalLoopBreaker();budget=body.get('max_completion_tokens') or body.get('max_tokens')
    async def add(k,v):
        if v:
            out.parts.append((k,v))
            if emit:await emit(k,v)
    async with c.stream('POST',CHAT,json=body) as r:
        async for obj in frames(r):
            prefix=obj.get('prompt_token_ids') or prefix
            if obj.get('usage'):
                u=obj['usage'];out.inputs=u['prompt_tokens'];out.outputs=u['completion_tokens']
            for ch in obj['choices']:
                d=ch['delta'];tokens=ch.get('token_ids') or d.get('token_ids') or []
                prefix=ch.get('prompt_token_ids') or prefix
                text=d.get('content');reason=d.get('reasoning') or d.get('reasoning_content')
                await add('reasoning_content',reason);await add('content',text)
                if ch.get('finish_reason'):out.finish=ch['finish_reason']
                done=done or bool(text) or 248069 in tokens or '</think>' in (reason or '')
                if not done:
                    ids.extend(tokens)
                    loop=any(detector.push(t) for t in tokens)
                    if prefix is None:
                        request={k:body[k] for k in ('model','messages','chat_template_kwargs')}
                        if 'reasoning_effort' in body:request['chat_template_kwargs']=dict(request['chat_template_kwargs'],reasoning_effort=body['reasoning_effort'])
                        response=await c.post('/tokenize',json=dict(request,add_generation_prompt=True));response.raise_for_status()
                        prefix=response.json()['tokens']
                    limit,threshold=boundary(budget,len(prefix))
                    if (loop or len(ids)>=threshold) and not ch.get('finish_reason') and len(ids)<limit:
                        cut=True;break
            if cut:break
    if not cut:return out
    prompt=prefix+ids+SUFFIX
    room=min(CONTEXT-len(prompt),limit-len(ids))
    if room<=0:out.finish='length';return out
    opts={k:v for k,v in body.items() if k in (*PRESETS[0],'model','seed','stop','frequency_penalty','cache_salt','stop_token_ids','logit_bias','ignore_eos','skip_special_tokens','include_stop_str_in_output','bad_words','allowed_token_ids')}
    continuation=dict(opts,prompt=prompt,add_special_tokens=False,stream=True,return_token_ids=True,max_tokens=room,stream_options={'include_usage':True})
    out.inputs=len(prefix)+len(prompt);out.outputs=len(ids)
    async with c.stream('POST','/v1/completions',json=continuation) as r:
        async for obj in frames(r):
            for ch in obj['choices']:
                await add('content',ch['text']);out.outputs+=len(ch.get('token_ids') or [])
                if ch.get('finish_reason'):out.finish=ch['finish_reason']
            if obj.get('usage'):out.outputs=len(ids)+obj['usage']['completion_tokens']
    return out

async def solve(c,b,consensus,emit):
    first=await generate(c,b,0,None if consensus else emit)
    if not consensus:return first
    second=await generate(c,b,1,None);answers=[first,second];chosen=first
    if not first.key or first.key!=second.key:
        third=await generate(c,b,2,None);answers.append(third)
        if second.key and second.key==third.key:chosen=second
    if emit:
        for k,v in chosen.parts:await emit(k,v)
    return Answer(chosen.parts,chosen.finish,sum(a.inputs for a in answers),sum(a.outputs for a in answers))

def encode(x):return json.dumps(x,ensure_ascii=False).encode()

class Output:
    def __init__(self,path,b,send):
        self.chat=path==CHAT;self.send=send;self.b=b;self.seq=0;self.started=False
        self.base=dict(id=('chatcmpl-' if self.chat else 'resp_')+uuid.uuid4().hex,model=b['model'])
        self.now=int(time.time());self.mid='msg_'+uuid.uuid4().hex
    def obj(self,answer=None):
        done=answer is not None;a=answer or Answer();p,g=a.inputs,a.outputs
        text=a.text('content');reason=a.text('reasoning_content')
        if self.chat:
            msg=dict(role='assistant',content=text)
            if reason:msg['reasoning_content']=reason
            return dict(self.base,created=self.now,object='chat.completion',choices=[dict(index=0,message=msg,finish_reason=a.finish)],usage=dict(prompt_tokens=p,completion_tokens=g,total_tokens=p+g))
        status=('completed' if a.finish=='stop' else 'incomplete') if done else 'in_progress'
        item=dict(type='message',id=self.mid,status=status,role='assistant',content=[dict(type='output_text',text=text,annotations=[])])
        return dict(self.base,object='response',created_at=self.now,status=status,output=[item] if done else [],error=None,store=False,
            incomplete_details={'reason':'max_output_tokens'} if status=='incomplete' else None,
            usage=dict(input_tokens=p,output_tokens=g,total_tokens=p+g) if done else None)
    async def write(self,data):await self.send(dict(type='http.response.body',body=data,more_body=True))
    async def event(self,name,**fields):
        t='response.'+name;obj=dict(fields,type=t,sequence_number=self.seq);self.seq+=1
        await self.write(b'event: '+t.encode()+b'\ndata: '+encode(obj)+b'\n\n')
    async def chat_chunk(self,d,finish=None,usage=None):
        obj=dict(self.base,object='chat.completion.chunk',created=self.now,choices=[dict(index=0,delta=d,finish_reason=finish)])
        if usage:obj.update(choices=[],usage=usage)
        await self.write(b'data: '+encode(obj)+b'\n\n')
    async def begin(self):
        self.started=True
        await self.send(dict(type='http.response.start',status=200,headers=[(b'content-type',b'text/event-stream'),(b'x-accel-buffering',b'no'),(b'cache-control',b'no-cache')]))
        if self.chat:await self.chat_chunk({'role':'assistant'})
        else:
            for name in ('created','in_progress'):await self.event(name,response=self.obj())
            await self.event('output_item.added',output_index=0,item=dict(id=self.mid,type='message',role='assistant',status='in_progress',content=[]))
            await self.event('content_part.added',**self.fields(),part=dict(type='output_text',text='',annotations=[]))
    def fields(self):return dict(item_id=self.mid,output_index=0,content_index=0)
    async def emit(self,k,v):
        if not self.started:await self.begin()
        if self.chat:await self.chat_chunk({k:v})
        elif k=='content':await self.event('output_text.delta',**self.fields(),delta=v,logprobs=[])
        else:await self.event('reasoning_text.delta',**self.fields(),delta=v)
    async def finish(self,a):
        if not self.started:await self.begin()
        obj=self.obj(a)
        if self.chat:
            await self.chat_chunk({},a.finish)
            if (self.b.get('stream_options') or {}).get('include_usage'):await self.chat_chunk({},usage=obj['usage'])
            await self.write(b'data: [DONE]\n\n')
        else:
            item=obj['output'][0];part=item['content'][0]
            await self.event('output_text.done',**self.fields(),text=part['text'],logprobs=[])
            await self.event('content_part.done',**self.fields(),part=part)
            await self.event('output_item.done',output_index=0,item=item)
            await self.event(obj['status'],response=obj)

async def send_json(send,obj,status=200):
    await send(dict(type='http.response.start',status=status,headers=[(b'content-type',b'application/json')]))
    await send(dict(type='http.response.body',body=encode(obj)))

HOP={b'connection',b'keep-alive',b'proxy-authenticate',b'proxy-authorization',b'te',b'trailer',b'transfer-encoding',b'upgrade'}
def headers(pairs,omit=()):
    skip=HOP.union(omit)
    for k,v in pairs:
        if k.lower()==b'connection':skip.update(x.strip().lower() for x in v.split(b','))
    return [(k.lower(),v) for k,v in pairs if k.lower() not in skip]

def native(b):
    items=b.get('messages',b.get('input'))
    if isinstance(items,list):
        for item in items:
            if item.get('type','message')!='message' or item.get('tool_calls') or item.get('role')=='tool':return True
            v=item.get('content')
            if isinstance(v,list) and any(t['type'] not in ('text','input_text','output_text') for t in v):return True
    return b.get('n',1)!=1 or any(b.get(k) for k in ('tools','tool_choice','response_format','previous_response_id','logprobs','return_token_ids','text','structured_outputs','store','background'))

class Gateway:
    def __init__(self,transport=None):
        self.base=os.getenv('DAILY_UPSTREAM','http://127.0.0.1:8001')
        self.pool=transport or httpx.AsyncHTTPTransport(limits=httpx.Limits(max_connections=256,max_keepalive_connections=64))

    async def forward(self,scope,raw,send):
        url=httpx.URL(self.base).copy_with(raw_path=scope['raw_path']+(b'?'+scope['query_string'] if scope['query_string'] else b''))
        req=httpx.Request(scope['method'],url,headers=headers(scope['headers'],(b'content-length',)),content=raw)
        r=await self.pool.handle_async_request(req)
        try:
            await send(dict(type='http.response.start',status=r.status_code,headers=headers(r.headers.raw)))
            if r.is_stream_consumed:await send(dict(type='http.response.body',body=r.content))
            else:
                async for buf in r.aiter_raw():await send(dict(type='http.response.body',body=buf,more_body=True))
                await send(dict(type='http.response.body',body=b''))
        finally:await r.aclose()

    async def work(self,scope,raw,send):
        path=scope['path']
        if scope['method']!='POST' or path not in (CHAT,RESP):return await self.forward(scope,raw,send)
        try:body=json.loads(raw)
        except (json.JSONDecodeError,UnicodeDecodeError):return await self.forward(scope,raw,send)
        if native(body):
            norm=normalize_native(body) if path==CHAT else None
            return await self.forward(scope,encode(norm) if norm is not None else raw,send)
        b,consensus,thinking=configure(body);b.setdefault('model',MODEL)
        if not thinking:return await self.forward(scope,encode(b),send)
        # Per-request cookie/auth state, shared socket pool owned by the ASGI lifespan.
        auth=headers(scope['headers'],(b'host',b'content-length',b'content-encoding',b'accept-encoding'))
        c=httpx.AsyncClient(base_url=self.base,transport=self.pool,headers=auth,timeout=None,trust_env=False)
        out=Output(path,b,send);stream=b.get('stream')
        try:a=await solve(c,b,consensus,out.emit if stream else None)
        except (httpx.HTTPError,ValueError) as exc:
            if not out.started:
                if isinstance(exc,httpx.HTTPStatusError):return await send_json(send,exc.response.json(),exc.response.status_code)
                return await send_json(send,{'error':{'message':str(exc)}},502)
            await out.write(b'data: '+encode({'error':{'message':str(exc)}})+b'\n\n')
        else:
            if not stream:return await send_json(send,out.obj(a))
            await out.finish(a)
        await send(dict(type='http.response.body',body=b''))

    async def __call__(self,scope,receive,send):
        if scope['type']=='lifespan':
            await receive();await send({'type':'lifespan.startup.complete'})
            await receive();await self.pool.aclose();await send({'type':'lifespan.shutdown.complete'});return
        raw=bytearray()
        while True:
            m=await receive()
            if m['type']=='http.disconnect':return
            raw.extend(m['body'])
            if not m.get('more_body'):break
        task=asyncio.create_task(self.work(scope,bytes(raw),send));disconnect=asyncio.create_task(receive())
        try:
            finished,_=await asyncio.wait((task,disconnect),return_when=asyncio.FIRST_COMPLETED)
            if task in finished:await task
        finally:
            for t in (task,disconnect):t.cancel()
            await asyncio.gather(task,disconnect,return_exceptions=True)
app=Gateway()
