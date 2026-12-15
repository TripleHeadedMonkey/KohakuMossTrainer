"""Ephemeral, bounded reference K/V for official MOSS edit inference only."""
class PreviewReferenceKV:
    def __init__(self,limit_bytes=256*1024**2):
        self.limit=limit_bytes
        self.entries={}
        self.complete=set()
        self.disabled=set()
        self.bytes=self.hits=0

    def get(self,stream,layer):
        if stream not in self.complete:
            return None
        value=self.entries[stream].get(layer)
        if value is not None:
            self.hits+=1
        return value

    def put(self,stream,layer,key,value):
        if stream in self.disabled or stream in self.complete:
            return
        group=self.entries.setdefault(stream,{})
        size=sum(x.numel()*x.element_size() for x in (key,value))
        if size+self.bytes>self.limit:
            self.bytes-=sum(x.numel()*x.element_size() for pair in group.values() for x in pair)
            self.entries.pop(stream,None)
            self.disabled.add(stream)
            return
        if layer in group:
            raise RuntimeError('An isolated edit preview visited a reference layer twice')
        self.bytes+=size
        group[layer]=(key.detach().clone(),value.detach().clone())

    def finish(self,stream,expected):
        if stream in self.disabled or stream in self.complete or expected==0:
            return
        if len(self.entries.get(stream,{}))!=expected:
            raise RuntimeError('Incomplete isolated reference cache cannot be reused')
        self.complete.add(stream)
