#include "bank.cuh"
#include "octets.cuh"

// A canonical tree places all long codes after all short codes in key order.
// Map both intervals into one compact shared table for a single lookup per pair.
template<int Prefix,bool Small=false,bool Direct=false,int Lookup=0>
__device__ __forceinline__ unsigned symbol_pair(unsigned view, unsigned cut,
                                                unsigned short_bins, const unsigned* table) {
    const unsigned key = view >> 16;
    if constexpr (Lookup==1) {
        unsigned entry=table[view>>(32-Prefix)];
        if(key>=cut) entry=table[(1u<<Prefix)+key-cut];
        return entry;
    }
    if constexpr (Lookup==2) {
        const unsigned hi=view>>(32-Prefix);
        const unsigned mask=(1u<<(32-__clz(65536u-cut))) - 1;
        const unsigned a=table[hi], b=table[(1u<<Prefix)+(key&mask)];
        return key<cut?a:b;
    }
    const unsigned slot = Direct || key < cut ? (view >> (32-Prefix)) : short_bins+key-cut;
    if constexpr (Small) return reinterpret_cast<const unsigned short*>(table)[slot];
    return table[slot];
}

__device__ __forceinline__ unsigned spread_low(unsigned v) {
    v=(v|(v<<12))&0x000f000fu;
    return (v|(v<<6))&0x03030303u;
}

__device__ __forceinline__ void native_write(uint2 v, unsigned tile, unsigned lane, const Bank& b,
                                             const byte* row, unsigned flavor, byte* dest) {
    const bool gu=b.kind==1||b.kind==2;
    const unsigned pos=gu?(tile&1)*32+lane:lane;
    const unsigned t=gu?tile/2:tile;
    if(row) {
        if(flavor==2) {
            const unsigned base=unsigned(row[(pos/4)&1])*0x01010101u;
            v.x=__vadd4(v.x,base);v.y=__vadd4(v.y,base);
        } else {
            const unsigned at=gu?((t/320)*4+(t&3))*128+2*pos:(t/272)*64+2*pos;
            const unsigned pair=reinterpret_cast<const unsigned short*>(row)[at/2];
            v.x=__vadd4(v.x,(pair&255)*0x01010101u);v.y=__vadd4(v.y,(pair>>8)*0x01010101u);
        }
    }
    byte* out=dest+(b.kind==2?b.second:b.first);
    if(!b.kind) {reinterpret_cast<uint2*>(out)[t*32+pos]=v;return;}
    const unsigned width=gu?512:256;
    out+=t*(width/4*3);
    reinterpret_cast<unsigned*>(out)[pos]=(v.x&0x3f3f3f3fu)|((v.y&0x30303030u)<<2);
    reinterpret_cast<unsigned short*>(out+width/2)[pos]=(v.y&15)|((v.y>>4)&0xf0)|((v.y>>8)&0xf00)|((v.y>>12)&0xf000);
}

template<bool Compact>
__device__ __forceinline__ unsigned row_pair(const byte* row,unsigned n,unsigned i) {
    if constexpr (!Compact) return reinterpret_cast<const unsigned short*>(row)[i/2];
    const auto* header=reinterpret_cast<const unsigned*>(row);
    const unsigned piece=header[i/64],width=(piece>>20)&15,base=piece>>24;
    const unsigned* payload=header+n/64+(piece&0xfffff);
    if(!width) return base*257;
    const unsigned bit=(i&63)*width;
    const unsigned pos=bit/32;
    const unsigned pair=__funnelshift_r(payload[pos],payload[pos+1],bit&31);
    const unsigned mask=(1u<<width)-1;
    return (base+(pair&mask))|((base+((pair>>width)&mask))<<8);
}

struct BiasCache {
    unsigned region, q0, q1, q2, q3;
    __device__ __forceinline__ unsigned gu_pair(unsigned tile) const {
        const unsigned x=(tile&4)?((tile&2)?q3:q2):((tile&2)?q1:q0);
        return (x>>((tile&1)*16))&65535;
    }
    template<bool Compact>
    __device__ __forceinline__ unsigned get(const byte* row,unsigned flavor,unsigned tile,unsigned lane,bool gu) {
        if(!row) return 0;
        if(flavor==2) return unsigned(row[(lane/4)&1])*257;
        const unsigned r=gu?tile/640:tile/272;
        if(region!=r) {
            region=r;
            if(gu) {
                const unsigned at=r*512+2*lane;
                q0=row_pair<Compact>(row,17408,at) | (row_pair<Compact>(row,17408,at+64)<<16);
                q1=row_pair<Compact>(row,17408,at+128) | (row_pair<Compact>(row,17408,at+192)<<16);
                q2=row_pair<Compact>(row,17408,at+256) | (row_pair<Compact>(row,17408,at+320)<<16);
                q3=row_pair<Compact>(row,17408,at+384) | (row_pair<Compact>(row,17408,at+448)<<16);
            } else q0=row_pair<Compact>(row,5120,r*64+2*lane);
        }
        if(!gu) return q0;
        return gu_pair(tile);
    }
};

template<bool Compact>
__device__ __forceinline__ unsigned dict_symbol(const unsigned short* raw,unsigned i,unsigned desc) {
    if constexpr (!Compact) return raw[i];
    const unsigned width=desc>>8,base=desc&255;
    if(width==8) return raw[i];
    const unsigned bit=i*width*2;
    const auto* data=reinterpret_cast<const unsigned*>(raw)+bit/32;
    const unsigned v=__funnelshift_r(data[0],data[1],bit&31);
    const unsigned mask=(1u<<width)-1;
    return ((base+(v&mask))&255)|(((base+((v>>width)&mask))&255)<<8);
}

template<bool Packed>
__device__ __forceinline__ unsigned group_offset(const unsigned* dir,unsigned group) {
    if constexpr (!Packed)return dir[group];
    const unsigned bit=20*group;
    return (__funnelshift_r(dir[bit/32],dir[bit/32+1],bit&31)&0xfffff)*4;
}

template<int Prefix,int Window,bool Quad=false,bool Fast=false,bool Native=false,bool Rolling=false,bool Cache=false,bool Compact=false,
         int Order=0,bool Lean=false,int Kind=-1,bool NoBias=false,bool FixedGU=false,bool Small=false,bool Direct=false,int Lookup=0,int Aligned=0,bool Trim=false>
__device__ void expand_pairs(const byte* arena, byte* dest, const Bank* banks) {
    extern __shared__ unsigned space[];
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const unsigned bank = Order==0 ? blockIdx.y*3+blockIdx.x%3 : (Order==1 ? blockIdx.y : blockIdx.x);
    const unsigned page = Order==0 ? blockIdx.x/3 : (Order==1 ? blockIdx.x : blockIdx.y);
    const unsigned group = page*(blockDim.x/32)+warp;
    Bank b = banks[bank];
    if constexpr (Kind>=0) {
        if(b.kind==2) b.first=b.second;
        b.kind=Kind;
    }
    const byte* archive = arena + b.source;
    const unsigned* h = reinterpret_cast<const unsigned*>(archive);
    auto* m = reinterpret_cast<uint4*>(space);
    if (threadIdx.x < 17) m[threadIdx.x] = reinterpret_cast<const uint4*>(archive+h[5])[threadIdx.x];
    __syncthreads();
    const unsigned cut = m[Prefix].w, short_bins = cut >> (16-Prefix);
    const unsigned span=65536-cut;
    const unsigned pow2=1u<<(32-__clz(span));
    const unsigned total=Lookup?(1u<<Prefix)+(Lookup==2?pow2:span):short_bins+span;
    unsigned* table = space+17*4;
    const auto* symbols = reinterpret_cast<const unsigned short*>(archive+h[10]);
    const auto* quads = reinterpret_cast<const unsigned*>(symbols);
    const unsigned book=Compact?h[13]:0;
    const bool wide=Small && (book>>8)>6;
    const unsigned base=(book&255)*0x01010101u;
    const bool single=h[9]==1;
    if (!single) {
        for (unsigned slot=threadIdx.x; slot<total; slot+=blockDim.x) {
            unsigned key=slot<short_bins ? slot << (16-Prefix) : cut+slot-short_bins;
            if constexpr (Lookup) {
                if(slot<(1u<<Prefix)) {
                    if(slot>=short_bins){table[slot]=0;continue;}
                    key=slot<<(16-Prefix);
                } else if constexpr (Lookup==1) key=cut+slot-(1u<<Prefix);
                else {
                    key=65536-pow2+slot-(1u<<Prefix);
                    if(key<cut){table[slot]=0;continue;}
                }
            }
            unsigned n=0;
            #pragma unroll
            for (unsigned stride=8;stride;stride>>=1) if (key>=m[n+stride].w) n+=stride;
            ++n;
            const uint4 entry=m[n];
            const unsigned sym=entry.y+(key>>(16-n))-entry.x;
            if constexpr (Quad)
                table[slot]=quads[sym]|((n-1)&3)|(((n-1)&12)<<6);
            else if constexpr (Small) {
                const unsigned value=dict_symbol<true>(symbols,sym,book);
                const unsigned short delta=(value-(book&255))&63;
                const unsigned short hi=((value>>8)-(book&255))&63;
                reinterpret_cast<unsigned short*>(table)[slot]=wide?(sym|((n-1)<<12)):
                    (delta|(hi<<8)|(((n-1)&3)<<6)|(((n-1)&12)<<12));
            } else table[slot]=dict_symbol<Compact>(symbols,sym,book) | (n<<16);
        }
    }
    __syncthreads();
    if (group>=h[4]) return;
    const unsigned tiles=h[3]/8;
    const byte* row = h[7] ? archive+h[7] : nullptr;
    const unsigned* col = h[8] ? reinterpret_cast<const unsigned*>(archive+h[8]) : nullptr;
    const auto* dir=reinterpret_cast<const unsigned*>(archive+h[6]);
    const unsigned begin=(Trim && h[14]==20)?group_offset<true>(dir,group):group_offset<false>(dir,group);
    const unsigned finish=(Trim && h[14]==20)?group_offset<true>(dir,group+1):group_offset<false>(dir,group+1);
    const auto* packet=reinterpret_cast<const unsigned*>(archive+begin);
    const auto* low_plane=Quad?reinterpret_cast<const unsigned short*>(archive+h[11]):nullptr;
    const unsigned nmask=Native?h[11]:0, flavor=Native?h[12]:0;
    unsigned payload_words=32+nmask,last_round=0,terminal_word=0;
    if constexpr (Trim) {
        const unsigned tag=reinterpret_cast<const byte*>(packet+32)[lane];
        const unsigned len=(tag&31)+1;
        last_round=tiles*2-2-(tag>>5);
        unsigned scan=len;
        #pragma unroll
        for(unsigned d=1;d<32;d*=2){
            const unsigned prev=__shfl_up_sync(Full,scan,d);
            if(lane>=d)scan+=prev;
        }
        const unsigned total_bits=__shfl_sync(Full,scan,31),bit=scan-len;
        const auto* end=packet+40+bit/32;
        terminal_word=__funnelshift_r(end[0],end[1],bit&31)<<(32-len);
        payload_words=40+(total_bits+31)/32;
    }
    const unsigned* src=packet+payload_words;
    const unsigned count=(finish-begin)/4-payload_words;
    const unsigned lead=Aligned?(reinterpret_cast<unsigned long long>(src)>>2)&31:0;
    const unsigned* const aligned_src=src-lead;
    unsigned long long buffer=static_cast<unsigned long long>(packet[lane])<<32;
    unsigned bits=32,cursor=0,start=0,limit=0;
    unsigned head=0,next=0,shift=0;
    if constexpr (Rolling) {head=packet[lane];next=src[lane];cursor=32;}
    BiasCache cache={0xffffffffu,0,0,0,0};
    if constexpr (FixedGU && Kind==1 && !NoBias) {
        const unsigned v=cache.get<Compact>(row,flavor,group*tiles,lane,true);
        if(flavor==2) cache.q0=cache.q1=cache.q2=cache.q3=v*65537u;
    }
    unsigned* local=table+(Small?((total+63)&~63u)/2:((total+31)&~31u))+warp*(Window/4);
    const unsigned lower=(1u<<lane)-1;
    if constexpr (Fast) {
        if(single) {
            for(unsigned t=0;t<tiles;++t) {
                const unsigned tile=group*tiles+t;
                uint2 v;
                if constexpr (Quad) {
                    const unsigned lo=low_plane[tile*32+lane];
                    v=make_uint2(quads[0]|spread_low(lo&255),quads[0]|spread_low(lo>>8));
                } else {
                    const unsigned x=dict_symbol<Compact>(symbols,0,Compact?h[13]:0)*65537u;
                    v=make_uint2(x,x);
                }
                if(col) {
                    const unsigned k=b.kind==1||b.kind==2?tile%80:tile%272;
                    v.x=__vadd4(v.x,col[k]);v.y=__vadd4(v.y,col[k]);
                }
                if constexpr (Cache) {
                    const unsigned pair=cache.get<Compact>(row,flavor,tile,lane,b.kind==1||b.kind==2);
                    v.x=__vadd4(v.x,(pair&255)*0x01010101u);v.y=__vadd4(v.y,(pair>>8)*0x01010101u);
                    native_write(v,tile,lane,b,nullptr,0,dest);
                } else if constexpr (Native) native_write(v,tile,lane,b,row,flavor,dest);
                else write_octet(v,tile,lane,b,row,dest);
            }
            return;
        }
    }
    const unsigned tail_tiles=(nmask+2)/2;
    #pragma unroll
    for(unsigned stage=0;stage<(Lean?2:1);++stage) {
    const unsigned end=Lean&&stage==0 ? tiles-tail_tiles : tiles;
    for (unsigned t=Lean&&stage==1 ? tiles-tail_tiles : 0;t<end;++t) {
        if constexpr (Window) {
            // Two refills can consume no more than 64 words in one native tile.
            if(cursor+(Quad?32:64)>limit) {
                start=(cursor+lead)&~31u;
                __syncwarp();
                if constexpr (Aligned==2) {
                    for(unsigned w=lane*4;w<Window/4;w+=128) {
                        const unsigned at=start+w,bound=count+lead;
                        uint4 val=make_uint4(0,0,0,0);
                        if(at+3<bound) val=*reinterpret_cast<const uint4*>(aligned_src+at);
                        else if(at<bound) {
                            val.x=aligned_src[at];
                            if(at+1<bound) val.y=aligned_src[at+1];
                            if(at+2<bound) val.z=aligned_src[at+2];
                        }
                        *reinterpret_cast<uint4*>(local+w)=val;
                    }
                } else {
                    for(unsigned w=lane;w<Window/4;w+=32) {
                        const unsigned at=start+w;
                        local[w]=at<count+lead?aligned_src[at]:0;
                    }
                }
                __syncwarp();limit=start+Window/4-lead;
            }
        }
        unsigned values[2];
        #pragma unroll
        for(unsigned half=0;half<(Quad?1:2);++half) {
            const unsigned view=Rolling?__funnelshift_lc(next,head,shift):unsigned(buffer>>32);
            const unsigned a=!Fast && single ? (unsigned(symbols[0])|(1u<<16)) :
                symbol_pair<Prefix,Small,Direct,Lookup>(view,cut,short_bins,table);
            const unsigned na=Small ? 1+(wide?(a>>12):((a>>6)&3)|((a>>12)&12)) : (Quad ? 1+((a&3)|((a>>6)&12)) : (a>>16));
            const unsigned next_view=Fast ? view<<na : unsigned((buffer<<na)>>32);
            const unsigned bpair=!Fast && single ? a :
                symbol_pair<Prefix,Small,Direct,Lookup>(next_view,cut,short_bins,table);
            const unsigned nb=Small ? 1+(wide?(bpair>>12):((bpair>>6)&3)|((bpair>>12)&12)) : (Quad ? 1+((bpair&3)|((bpair>>6)&12)) : (bpair>>16));
            const unsigned used=na+nb;
            if constexpr (Quad) {
                const unsigned lo=low_plane[(group*tiles+t)*32+lane];
                values[0]=(a&0xfcfcfcfcu)|spread_low(lo&255);
                values[1]=(bpair&0xfcfcfcfcu)|spread_low(lo>>8);
            } else if constexpr (Small) {
                if(wide) values[half]=dict_symbol<true>(symbols,a&4095,book)|(dict_symbol<true>(symbols,bpair&4095,book)<<16);
                else values[half]=__vadd4((a|(bpair<<16))&0x3f3f3f3fu,base);
            } else values[half]=(a & 65535) | (bpair<<16);
            if constexpr (Rolling) shift+=used;
            else {bits-=used;buffer<<=used;}
            if((Lean&&stage==0) || (!Quad && half==0) || t+1<tiles) {
                const bool needs=Rolling ? shift>32 : bits<32;
                unsigned mask=__ballot_sync(Full,needs);
                if constexpr (Trim) {
                    if(stage)mask&=__ballot_sync(Full,t*2+half<last_round);
                } else if constexpr (Native) {
                    const unsigned half_index=t*2+half, first_mask=tiles*2-1-nmask;
                    if((!Lean || stage) && half_index>=first_mask) mask &= ~packet[32+half_index-first_mask];
                }
                if(needs) {
                    unsigned fresh=Trim && stage && t*2+half==last_round ? terminal_word : 0;
                    if(!Native || (Lean&&stage==0) || ((mask>>lane)&1)) {
                        const unsigned i=cursor+__popc(mask&lower);
                        fresh=Window?local[i+lead-start]:src[i];
                    }
                    if constexpr (Rolling) {head=next;next=fresh;shift-=32;}
                    else {buffer|=static_cast<unsigned long long>(fresh)<<(32-bits);bits+=32;}
                }
                cursor+=__popc(mask);
            }
        }
        const unsigned tile=group*tiles+t;
        uint2 octet=make_uint2(values[0],values[1]);
        if(!Lean && col) {
            const unsigned k=(b.kind==1||b.kind==2)?tile%80:tile%272;
            octet.x=__vadd4(octet.x,col[k]);octet.y=__vadd4(octet.y,col[k]);
        }
        if constexpr (NoBias) native_write(octet,tile,lane,b,nullptr,0,dest);
        else if constexpr (Cache) {
            const unsigned pair=(FixedGU && Kind==1) ? cache.gu_pair(tile) : cache.get<Compact>(row,flavor,tile,lane,b.kind==1||b.kind==2);
            octet.x=__vadd4(octet.x,(pair&255)*0x01010101u);octet.y=__vadd4(octet.y,(pair>>8)*0x01010101u);
            native_write(octet,tile,lane,b,nullptr,0,dest);
        } else if constexpr (Native) native_write(octet,tile,lane,b,row,flavor,dest);
        else write_octet(octet,tile,lane,b,row,dest);
    }
    }
}

#define PAIR(name,prefix,window) extern "C" __global__ void name( \
    const byte* a,byte* o,const Bank* b){expand_pairs<prefix,window>(a,o,b);}
PAIR(pair10_direct,10,0)
PAIR(pair11_direct,11,0)
PAIR(pair12_direct,12,0)
PAIR(pair13_direct,13,0)
PAIR(pair10_tile,10,1024)
PAIR(pair11_tile,11,1024)
PAIR(pair12_tile,12,1024)
PAIR(pair11_wide,11,2048)
PAIR(pair12_wide,12,2048)

#define FAST(name,prefix,window,quad) extern "C" __global__ void name( \
    const byte* a,byte* o,const Bank* b){expand_pairs<prefix,window,quad,true>(a,o,b);}
FAST(fpair11_wide,11,2048,false)
FAST(fpair12_wide,12,2048,false)
FAST(fpair12_mid,12,1536,false)
FAST(quad11_direct,11,0,true)
FAST(quad12_direct,12,0,true)
FAST(quad11_tile,11,1024,true)
FAST(quad12_tile,12,1024,true)
FAST(quad11_wide,11,2048,true)
FAST(quad12_wide,12,2048,true)
FAST(quad13_tile,13,1024,true)

#define NATIVE(name,prefix,window,native,roll) extern "C" __global__ void name( \
    const byte* a,byte* o,const Bank* b){expand_pairs<prefix,window,false,true,native,roll>(a,o,b);}
NATIVE(rpair11_wide,11,2048,false,true)
NATIVE(rpair12_wide,12,2048,false,true)
NATIVE(native11_wide,11,2048,true,false)
NATIVE(native12_wide,12,2048,true,false)
NATIVE(native11_roll,11,2048,true,true)
NATIVE(native12_roll,12,2048,true,true)
NATIVE(native12_tile,12,1024,true,true)
NATIVE(native12_direct,12,0,true,true)

#define CACHED(name,prefix,window,compact) extern "C" __global__ void name( \
    const byte* a,byte* o,const Bank* b){expand_pairs<prefix,window,false,true,true,true,true,compact>(a,o,b);}
CACHED(cache11_1536,11,1536,false)
CACHED(cache11_2048,11,2048,false)
CACHED(comp10_1536,10,1536,true)
CACHED(comp11_1024,11,1024,true)
CACHED(comp11_1280,11,1280,true)
CACHED(comp11_1536,11,1536,true)
CACHED(comp11_1792,11,1792,true)
CACHED(comp11_2048,11,2048,true)
CACHED(comp11_2560,11,2560,true)
CACHED(comp12_1280,12,1280,true)
CACHED(comp12_1536,12,1536,true)
CACHED(comp12_2048,12,2048,true)

// Hoist terminal refill handling out of the regular tiles. Native compact v4 has no column predictor.
template<int P,int W,int O,bool Special>
__device__ __forceinline__ void compact_tiles(const byte* a,byte* d,const Bank* b) {
    if constexpr (!Special) expand_pairs<P,W,false,true,true,true,true,true,O,true>(a,d,b);
    else {
        const unsigned bank=O==0?blockIdx.y*3+blockIdx.x%3:(O==1?blockIdx.y:blockIdx.x);
        const unsigned k=b[bank].kind;
        if(k==1 || k==2) expand_pairs<P,W,false,true,true,true,true,true,O,true,1>(a,d,b);
        else if(k==3) expand_pairs<P,W,false,true,true,true,true,true,O,true,3>(a,d,b);
        else expand_pairs<P,W,false,true,true,true,true,true,O,true,0>(a,d,b);
    }
}
#define TILES(name,p,w,o,s) extern "C" __global__ void name(const byte* a,byte* d,const Bank* b) {compact_tiles<p,w,o,s>(a,d,b);}
TILES(lean_layer,11,1792,0,false)
TILES(lean_bank,11,1792,1,false)
TILES(lean_stripe,11,1792,2,false)
TILES(kind_layer,11,1792,0,true)
TILES(kind_bank,11,1792,1,true)
TILES(kind_stripe,11,1792,2,true)
TILES(kind_wide_layer,11,2048,0,true)
TILES(kind_wide_bank,11,2048,1,true)
TILES(kind_wide_stripe,11,2048,2,true)

template<int P,int W,int O,int K>
__device__ void compact_bias(const byte* a,byte* d,const Bank* banks,const Bank& b) {
    const auto* h=reinterpret_cast<const unsigned*>(a+b.source);
    if(!h[7]) expand_pairs<P,W,false,true,true,true,true,true,O,true,K,true>(a,d,banks);
    else expand_pairs<P,W,false,true,true,true,true,true,O,true,K,false,true>(a,d,banks);
}
template<int P,int W,int O>
__device__ __forceinline__ void fixed_groups(const byte* a,byte* d,const Bank* banks) {
    const unsigned i=O==0?blockIdx.y*3+blockIdx.x%3:(O==1?blockIdx.y:blockIdx.x);
    const Bank b=banks[i];
    if(b.kind==1 || b.kind==2) compact_bias<P,W,O,1>(a,d,banks,b);
    else if(b.kind==3) compact_bias<P,W,O,3>(a,d,banks,b);
    else compact_bias<P,W,O,0>(a,d,banks,b);
}
#define FIXED(name,p,w,o) extern "C" __global__ void name(const byte* a,byte* d,const Bank* b){fixed_groups<p,w,o>(a,d,b);}
FIXED(fixed1280_layer,11,1280,0)
FIXED(fixed1536_layer,11,1536,0)
FIXED(fixed1792_layer,11,1792,0)
FIXED(fixed2048_layer,11,2048,0)
FIXED(fixed1792_bank,11,1792,1)
FIXED(fixed1792_stripe,11,1792,2)
FIXED(fixed12_layer,12,1792,0)

template<int P,int W,int O>
__device__ __forceinline__ void small_groups(const byte* a,byte* d,const Bank* banks) {
    const unsigned i=O==0?blockIdx.y*3+blockIdx.x%3:(O==1?blockIdx.y:blockIdx.x);
    const unsigned k=banks[i].kind;
    if(k==1||k==2) expand_pairs<P,W,false,true,true,true,true,true,O,true,1,false,false,true>(a,d,banks);
    else if(k==3) expand_pairs<P,W,false,true,true,true,true,true,O,true,3,false,false,true>(a,d,banks);
    else expand_pairs<P,W,false,true,true,true,true,true,O,true,0,false,false,true>(a,d,banks);
}
#define SMALL(name,p,w,o) extern "C" __global__ void name(const byte* a,byte* d,const Bank* b){small_groups<p,w,o>(a,d,b);}
SMALL(small1280_layer,11,1280,0)
SMALL(small1536_layer,11,1536,0)
SMALL(small1792_layer,11,1792,0)
SMALL(small2048_layer,11,2048,0)
SMALL(small1792_bank,11,1792,1)
SMALL(small1792_stripe,11,1792,2)
SMALL(small12_layer,12,1792,0)

template<int P,int W,int O>
__device__ __forceinline__ void direct_groups(const byte* a,byte* d,const Bank* banks) {
    const unsigned i=O==0?blockIdx.y*3+blockIdx.x%3:(O==1?blockIdx.y:blockIdx.x);
    const unsigned k=banks[i].kind;
    if(k==1||k==2) expand_pairs<P,W,false,true,true,true,true,true,O,true,1,false,false,false,true>(a,d,banks);
    else if(k==3) expand_pairs<P,W,false,true,true,true,true,true,O,true,3,false,false,false,true>(a,d,banks);
    else expand_pairs<P,W,false,true,true,true,true,true,O,true,0,false,false,false,true>(a,d,banks);
}
#define DIRECT(name,p,w,o) extern "C" __global__ void name(const byte* a,byte* d,const Bank* b){direct_groups<p,w,o>(a,d,b);}
DIRECT(d12_1280_layer,12,1280,0)
DIRECT(d12_1792_layer,12,1792,0)
DIRECT(d12_2048_layer,12,2048,0)
DIRECT(d12_1792_bank,12,1792,1)
DIRECT(d12_1792_stripe,12,1792,2)
DIRECT(d13_1536_layer,13,1536,0)
DIRECT(d13_2048_layer,13,2048,0)

template<int P,int L> __device__ void speculative_lookup(const byte* a,byte* d,const Bank* banks) {
    const unsigned k=banks[blockIdx.y*3+blockIdx.x%3].kind;
    if(k==1||k==2) expand_pairs<P,1792,false,true,true,true,true,true,0,true,1,false,false,false,false,L>(a,d,banks);
    else if(k==3) expand_pairs<P,1792,false,true,true,true,true,true,0,true,3,false,false,false,false,L>(a,d,banks);
    else expand_pairs<P,1792,false,true,true,true,true,true,0,true,0,false,false,false,false,L>(a,d,banks);
}
#define SPEC(name,p,l) extern "C" __global__ void name(const byte* a,byte* d,const Bank* b){speculative_lookup<p,l>(a,d,b);}
SPEC(split11_layer,11,1)
SPEC(split12_layer,12,1)
SPEC(split13_layer,13,1)
SPEC(load11_layer,11,2)
SPEC(load12_layer,12,2)

template<int W,int O,int A> __device__ void aligned_groups(const byte* a,byte* d,const Bank* banks) {
    const unsigned i=O==0?blockIdx.y*3+blockIdx.x%3:(O==1?blockIdx.y:blockIdx.x);
    const unsigned k=banks[i].kind;
    if(k==1||k==2) expand_pairs<11,W,false,true,true,true,true,true,O,true,1,false,false,false,false,0,A>(a,d,banks);
    else if(k==3) expand_pairs<11,W,false,true,true,true,true,true,O,true,3,false,false,false,false,0,A>(a,d,banks);
    else expand_pairs<11,W,false,true,true,true,true,true,O,true,0,false,false,false,false,0,A>(a,d,banks);
}
#define ALIGN(name,w,o,mode) extern "C" __global__ void name(const byte* a,byte* d,const Bank* b){aligned_groups<w,o,mode>(a,d,b);}
ALIGN(align1280_layer,1280,0,1)
ALIGN(align1792_layer,1792,0,1)
ALIGN(vector1280_layer,1280,0,2)
ALIGN(vector1536_layer,1536,0,2)
ALIGN(vector1792_layer,1792,0,2)
ALIGN(vector2048_layer,2048,0,2)
ALIGN(vector2560_layer,2560,0,2)
ALIGN(vector1792_bank,1792,1,2)
ALIGN(vector1792_stripe,1792,2,2)

// Three head words cover a complete eight-value tile even if it begins at bit 31.
// The second prefix chain can run before another lane has supplied a refill.
template<int W,int O,int K>
__device__ void decode_dual(const byte* input,byte* dest,const Bank* banks) {
    extern __shared__ unsigned sm[];
    const unsigned lane=threadIdx.x&31,warp=threadIdx.x>>5;
    const unsigned i=O==0?blockIdx.y*3+blockIdx.x%3:(O==1?blockIdx.y:blockIdx.x);
    const unsigned page=O==0?blockIdx.x/3:(O==1?blockIdx.x:blockIdx.y);
    const unsigned group=page*(blockDim.x>>5)+warp;
    Bank b=banks[i];
    if(b.kind==2)b.first=b.second;
    b.kind=K;
    const byte* archive=input+b.source;
    const auto* h=reinterpret_cast<const unsigned*>(archive);
    auto* m=reinterpret_cast<uint4*>(sm);
    if(threadIdx.x<17)m[threadIdx.x]=reinterpret_cast<const uint4*>(archive+h[5])[threadIdx.x];
    __syncthreads();
    constexpr int P=11;
    const unsigned cut=m[P].w,head_slots=cut>>(16-P),total=head_slots+65536-cut;
    auto* table=sm+68;
    const auto* syms=reinterpret_cast<const unsigned short*>(archive+h[10]);
    if(h[9]>1) {
        for(unsigned s=threadIdx.x;s<total;s+=blockDim.x) {
            const unsigned key=s<head_slots?s<<(16-P):cut+s-head_slots;
            unsigned n=0;
            #pragma unroll
            for(unsigned j=8;j;j>>=1)if(key>=m[n+j].w)n+=j;
            const uint4 e=m[++n];
            table[s]=dict_symbol<true>(syms,e.y+(key>>(16-n))-e.x,h[13])|(n<<16);
        }
    } else if(!threadIdx.x) table[0]=dict_symbol<true>(syms,0,h[13])|(1u<<16);
    __syncthreads();
    if(group>=h[4])return;
    const unsigned tiles=h[3]/8,tail=h[11],first_tail=tiles-1-tail/2;
    const auto* dir=reinterpret_cast<const unsigned*>(archive+h[6]);
    const auto* packet=reinterpret_cast<const unsigned*>(archive+dir[group]);
    const auto* src=packet+96+tail;
    const unsigned count=(dir[group+1]-dir[group])/4-96-tail;
    const unsigned* masks=packet+96;
    const byte* row=h[7]?archive+h[7]:nullptr;
    const unsigned flavor=h[12],lower=(1u<<lane)-1;
    unsigned a=packet[lane],b1=packet[32+lane],c=packet[64+lane],shift=0,cursor=0,start=0,limit=0;
    auto* window=table+((total+31)&~31u)+warp*(W/4);
    BiasCache cache={0xffffffffu,0,0,0,0};
    #pragma unroll
    for(unsigned phase=0;phase<2;++phase) {
        const unsigned end=phase?tiles:first_tail;
        for(unsigned t=phase?first_tail:0;t<end;++t) {
            if(cursor+64>limit) {
                start=cursor&~31u;
                __syncwarp();
                for(unsigned j=lane;j<W/4;j+=32)window[j]=start+j<count?src[start+j]:0;
                __syncwarp();
                limit=start+W/4;
            }
            unsigned pos=shift;
            uint2 result;
            #pragma unroll
            for(int half=0;half<2;++half){
                unsigned view;
                if(!half || pos<32)view=__funnelshift_lc(b1,a,pos);
                else view=__funnelshift_lc(c,b1,pos-32);
                const unsigned x=symbol_pair<P>(view,cut,head_slots,table);
                const unsigned y=symbol_pair<P>(view<<(x>>16),cut,head_slots,table);
                const unsigned val=(x&65535)|(y<<16);
                if(!half)result.x=val;else result.y=val;
                pos+=(x>>16)+(y>>16);
            }
            if(!phase || t+1<tiles){
                const bool one=pos>=32,two=pos>=64;
                unsigned m1=__ballot_sync(Full,one),m2=__ballot_sync(Full,two);
                if(phase){m1&=~masks[2*(t-first_tail)];m2&=~masks[2*(t-first_tail)+1];}
                const unsigned n1=__popc(m1);
                unsigned x=0,y=0;
                if(one && (!phase||((m1>>lane)&1)))x=window[cursor-start+__popc(m1&lower)];
                if(two && (!phase||((m2>>lane)&1)))y=window[cursor-start+n1+__popc(m2&lower)];
                if(two){a=c;b1=x;c=y;}else if(one){a=b1;b1=c;c=x;}
                shift=pos&31;cursor+=n1+__popc(m2);
            }
            const unsigned tile=group*tiles+t;
            if(row) {
                const unsigned pair=cache.get<true>(row,flavor,tile,lane,K==1);
                result.x=__vadd4(result.x,(pair&255)*0x01010101u);
                result.y=__vadd4(result.y,(pair>>8)*0x01010101u);
            }
            native_write(result,tile,lane,b,nullptr,0,dest);
        }
    }
}
template<int W,int O> __device__ void dual_groups(const byte* a,byte* d,const Bank* b) {
    const unsigned i=O==0?blockIdx.y*3+blockIdx.x%3:(O==1?blockIdx.y:blockIdx.x);
    const unsigned k=b[i].kind;
    if(k==1 || k==2)decode_dual<W,O,1>(a,d,b);
    else if(k==3)decode_dual<W,O,3>(a,d,b);
    else decode_dual<W,O,0>(a,d,b);
}
#define DUAL(name,w,o) extern "C" __global__ void name(const byte* a,byte* d,const Bank* b){dual_groups<w,o>(a,d,b);}
DUAL(dual1280_layer,1280,0)
DUAL(dual1536_layer,1536,0)
DUAL(dual1792_layer,1792,0)
DUAL(dual2048_layer,2048,0)
DUAL(dual1792_bank,1792,1)
DUAL(dual1792_stripe,1792,2)

template<int W,int O,int L> __device__ void trimmed_groups(const byte* a,byte* d,const Bank* banks) {
    const unsigned i=O==0?blockIdx.y*3+blockIdx.x%3:(O==1?blockIdx.y:blockIdx.x);
    const unsigned k=banks[i].kind;
    if(k==1||k==2) expand_pairs<11,W,false,true,true,true,true,true,O,true,1,false,false,false,false,L,0,true>(a,d,banks);
    else if(k==3) expand_pairs<11,W,false,true,true,true,true,true,O,true,3,false,false,false,false,L,0,true>(a,d,banks);
    else expand_pairs<11,W,false,true,true,true,true,true,O,true,0,false,false,false,false,L,0,true>(a,d,banks);
}
#define TRIM(name,w,o,l) extern "C" __global__ void name(const byte* a,byte* d,const Bank* b){trimmed_groups<w,o,l>(a,d,b);}
TRIM(trim1280_layer,1280,0,0)
TRIM(trim1536_layer,1536,0,0)
TRIM(trim1792_layer,1792,0,0)
TRIM(trim2048_layer,2048,0,0)
TRIM(trim1792_bank,1792,1,0)
TRIM(trim1792_stripe,1792,2,0)
TRIM(trim_load_layer,1792,0,2)
