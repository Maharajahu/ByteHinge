#include "prefix.cu"

// Short restart groups normally need a length and refill position for each lane's
// final word. Once only a few tiles remain, request a nibble or byte only when
// the bits already in registers identify an ambiguous code prefix.
template<int Bits,int Window,int Order,int Kind>
__device__ void suffix_group(const byte* arena,byte* dest,const Bank* banks) {
    extern __shared__ unsigned shared[];
    const unsigned lane=threadIdx.x&31,warp=threadIdx.x>>5;
    const unsigned id=Order?blockIdx.y:blockIdx.y*3+blockIdx.x%3;
    const unsigned page=Order?blockIdx.x:blockIdx.x/3;
    Bank bank=banks[id];
    if(bank.kind==2)bank.first=bank.second;
    bank.kind=Kind;
    const byte* data=arena+bank.source;
    const auto* h=reinterpret_cast<const unsigned*>(data);
    auto* meta=reinterpret_cast<uint4*>(shared);
    if(threadIdx.x<17)meta[threadIdx.x]=reinterpret_cast<const uint4*>(data+h[5])[threadIdx.x];
    __syncthreads();
    const unsigned cut=meta[11].w,short_bins=cut>>5,total=short_bins+65536-cut;
    const auto* symbols=reinterpret_cast<const unsigned short*>(data+h[10]);
    unsigned* table=shared+68;
    for(unsigned i=threadIdx.x;i<total;i+=blockDim.x) {
        const unsigned key=i<short_bins?i<<5:cut+i-short_bins;
        unsigned n=0;
        #pragma unroll
        for(unsigned d=8;d>0;d>>=1)if(key>=meta[n+d].w)n+=d;
        const uint4 entry=meta[++n];
        const unsigned sym=entry.y+(key>>(16-n))-entry.x;
        table[i]=dict_symbol<true>(symbols,sym,h[13])|(n<<16);
    }
    __syncthreads();
    const unsigned group=page*(blockDim.x/32)+warp;
    if(group>=h[4])return;
    const unsigned tiles=h[3]/8,body=tiles-h[11];
    const auto* dir=reinterpret_cast<const unsigned*>(data+h[6]);
    const unsigned begin=group_offset<true>(dir,group),end=group_offset<true>(dir,group+1);
    const auto* initial=reinterpret_cast<const unsigned*>(data+begin);
    const auto* src=initial+32;
    const unsigned count=(end-begin)/4-32,lower=(1u<<lane)-1;
    const byte* predictor=h[7]?data+h[7]:nullptr;
    BiasCache cache={0xffffffffu,0,0,0,0};
    unsigned head=initial[lane],next=src[lane],shift=0,cursor=32,start=0,limit=0;
    unsigned* window=table+((total+31)&~31u)+warp*(Window/4);

    for(unsigned t=0;t<body;++t) {
        if(cursor+64>limit){
            start=cursor&~31u;
            __syncwarp();
            for(unsigned w=lane;w<Window/4;w+=32)window[w]=start+w<count?src[start+w]:0;
            __syncwarp();limit=start+Window/4;
        }
        uint2 result;
        #pragma unroll
        for(int half=0;half<2;++half){
            const unsigned view=__funnelshift_lc(next,head,shift);
            const unsigned first=symbol_pair<11>(view,cut,short_bins,table);
            const unsigned second=symbol_pair<11>(view<<(first>>16),cut,short_bins,table);
            const unsigned value=(first&65535)|(second<<16);
            if(!half) result.x=value;else result.y=value;
            shift+=(first>>16)+(second>>16);
            const bool need=shift>32;
            const unsigned mask=__ballot_sync(Full,need);
            if(need){head=next;next=window[cursor-start+__popc(mask&lower)];shift-=32;}
            cursor+=__popc(mask);
        }
        const unsigned tile=group*tiles+t;
        if(predictor){const unsigned pair=cache.get<true>(predictor,h[12],tile,lane,Kind==1);
            result.x=__vadd4(result.x,(pair&255)*0x01010101u);result.y=__vadd4(result.y,(pair>>8)*0x01010101u);}
        native_write(result,tile,lane,bank,nullptr,0,dest);
    }
    unsigned long long buffer=((static_cast<unsigned long long>(head)<<32)|next)<<shift;
    unsigned valid=64-shift,chunks=0;
    const unsigned* suffix=src+cursor;
    for(unsigned t=body;t<tiles;++t) {
        unsigned pairs[4];
        #pragma unroll
        for(int j=0;j<4;++j){
            unsigned v=symbol_pair<11>(unsigned(buffer>>32),cut,short_bins,table);
            #pragma unroll 1
            for(int refill=0;refill<16/Bits;++refill) {
                const bool need=(v>>16)>valid;
                const unsigned mask=__ballot_sync(Full,need);
                if(!mask)break;
                if(need){
                    const unsigned i=chunks+__popc(mask&lower),per_word=32/Bits;
                    const unsigned piece=(suffix[i/per_word]>>((i%per_word)*Bits))&((1u<<Bits)-1);
                    valid+=Bits;buffer|=static_cast<unsigned long long>(piece)<<(64-valid);
                    v=symbol_pair<11>(unsigned(buffer>>32),cut,short_bins,table);
                }
                chunks+=__popc(mask);
            }
            pairs[j]=v;valid-=v>>16;buffer<<=v>>16;
        }
        uint2 result=make_uint2((pairs[0]&65535)|(pairs[1]<<16),(pairs[2]&65535)|(pairs[3]<<16));
        const unsigned tile=group*tiles+t;
        if(predictor){const unsigned pair=cache.get<true>(predictor,h[12],tile,lane,Kind==1);
            result.x=__vadd4(result.x,(pair&255)*0x01010101u);result.y=__vadd4(result.y,(pair>>8)*0x01010101u);}
        native_write(result,tile,lane,bank,nullptr,0,dest);
    }
}

template<int B,int W,int O> __device__ void suffix_bank(const byte* a,byte* d,const Bank* banks) {
    const unsigned i=O?blockIdx.y:blockIdx.y*3+blockIdx.x%3;
    const unsigned k=banks[i].kind;
    if(k==1||k==2)suffix_group<B,W,O,1>(a,d,banks);
    else if(k==3)suffix_group<B,W,O,3>(a,d,banks);
    else suffix_group<B,W,O,0>(a,d,banks);
}
#define SUFFIX(name,b,w,o) extern "C" __global__ void name(const byte* a,byte* d,const Bank* banks){suffix_bank<b,w,o>(a,d,banks);}
SUFFIX(tail4_1280_bank,4,1280,1)
SUFFIX(tail4_1792_bank,4,1792,1)
SUFFIX(tail4_2048_bank,4,2048,1)
SUFFIX(tail4_1792_layer,4,1792,0)
SUFFIX(tail4_3072_bank,4,3072,1)
SUFFIX(tail8_1792_bank,8,1792,1)
SUFFIX(tail8_2048_layer,8,2048,0)
