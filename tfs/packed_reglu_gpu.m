// Metal transport and dependency scheduling only. Gate arithmetic lives on GPU.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

@interface PRGPU : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLBuffer> buffers[16];
    id<MTLComputePipelineState> initConstants,initInputs,gatePipe,narrowPipe,gather;
    id<MTLBuffer> gpuOffsets;
    uint32_t nw,nf,no,ny,nc,levels;
    uint32_t *offsets;
    double gpuSeconds;
    uint64_t submissions;
}
@end
@implementation PRGPU
- (void)dealloc {free(offsets);}
@end

static void message(char *dst,uint64_t cap,NSString *text) {
    if(cap)snprintf(dst,(size_t)cap,"%s",text.UTF8String);
}

void *prg_create(const char *source,uint32_t nw,uint32_t nf,uint32_t no,uint32_t ny,uint32_t nc,
                 const void **arrays,const uint64_t *sizes,char *error,uint64_t cap) {
    @autoreleasepool {
        PRGPU *p=[PRGPU new];p->nw=nw;p->nf=nf;p->no=no;p->ny=ny;p->nc=nc;
        p->device=MTLCreateSystemDefaultDevice();p->queue=[p->device newCommandQueue];
        if(!p->queue){message(error,cap,@"No Metal device/queue; no CPU fallback");return NULL;}
        NSError *err=nil;MTLCompileOptions *opts=[MTLCompileOptions new];
        opts.languageVersion=MTLLanguageVersion3_1;
        id<MTLLibrary> lib=[p->device newLibraryWithSource:@(source) options:opts error:&err];
        if(!lib){message(error,cap,err.localizedDescription);return NULL;}
        p->initConstants=[p->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"constants"] error:&err];
        p->initInputs=[p->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"inputs"] error:&err];
        p->gatePipe=[p->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gates"] error:&err];
        p->narrowPipe=[p->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"narrow"] error:&err];
        p->gather=[p->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"outputs"] error:&err];
        if(!p->initConstants||!p->initInputs||!p->gatePipe||!p->narrowPipe||!p->gather){message(error,cap,err.localizedDescription);return NULL;}
        // Linear-time topological levelization; original row/edge order is retained.
        uint32_t *depth=calloc(nw,sizeof(uint32_t)),*level=calloc(no?no:1,sizeof(uint32_t));
        if(!depth||!level){free(depth);free(level);message(error,cap,@"Schedule allocation failed");return NULL;}
        const uint32_t *ow=arrays[3],*lp=arrays[4],*li=arrays[5],*gp=arrays[7],*gi=arrays[8];
        for(uint32_t row=0;row<no;++row) {
            uint32_t d=0;
            for(uint32_t j=lp[row];j<lp[row+1];++j)if(depth[li[j]]>d)d=depth[li[j]];
            for(uint32_t j=gp[row];j<gp[row+1];++j)if(depth[gi[j]]>d)d=depth[gi[j]];
            level[row]=d;depth[ow[row]]=d+1;if(d+1>p->levels)p->levels=d+1;
        }
        free(depth);
        p->offsets=calloc((size_t)p->levels+1,sizeof(uint32_t));
        if(!p->offsets){free(level);message(error,cap,@"Schedule offsets allocation failed");return NULL;}
        for(uint32_t row=0;row<no;++row)++p->offsets[level[row]+1];
        for(uint32_t i=1;i<=p->levels;++i)p->offsets[i]+=p->offsets[i-1];
        p->gpuOffsets=[p->device newBufferWithBytes:p->offsets length:((size_t)p->levels+1)*4 options:MTLResourceStorageModeShared];
        if(!p->gpuOffsets){free(level);message(error,cap,@"GPU offsets allocation failed");return NULL;}
        uint32_t *cursor=malloc(((size_t)p->levels+1)*4);
        if(!cursor){free(level);message(error,cap,@"Schedule cursor allocation failed");return NULL;}
        memcpy(cursor,p->offsets,((size_t)p->levels+1)*4);
        p->buffers[11]=[p->device newBufferWithLength:MAX((uint64_t)no*4,4) options:MTLResourceStorageModeShared];
        if(!p->buffers[11]){free(level);free(cursor);message(error,cap,@"GPU schedule allocation failed");return NULL;}
        uint32_t *order=p->buffers[11].contents;
        for(uint32_t row=0;row<no;++row)order[cursor[level[row]]++]=row;
        free(level);free(cursor);
        for(int i=0;i<11;++i) {
            p->buffers[i]=[p->device newBufferWithLength:MAX(sizes[i],4) options:MTLResourceStorageModeShared];
            if(!p->buffers[i]){message(error,cap,@"Packed buffer allocation failed");return NULL;}
            if(sizes[i])memcpy(p->buffers[i].contents,arrays[i],sizes[i]);
        }
        uint64_t extra[4]={(uint64_t)nw*8,(uint64_t)nf*8,(uint64_t)ny*8,4};
        for(int i=0;i<4;++i) {
            p->buffers[12+i]=[p->device newBufferWithLength:MAX(extra[i],4) options:MTLResourceStorageModeShared];
            if(!p->buffers[12+i]){message(error,cap,@"GPU working-buffer allocation failed");return NULL;}
        }
        return (__bridge_retained void *)p;
    }
}

static void dispatch(id<MTLComputeCommandEncoder> enc,id<MTLComputePipelineState> pipe,uint32_t start,uint32_t count) {
    if(!count)return;
    uint32_t span[2]={start,count};[enc setComputePipelineState:pipe];
    [enc setBytes:span length:sizeof(span) atIndex:16];
    [enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(MIN(256,pipe.maxTotalThreadsPerThreadgroup),1,1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

int prg_step(void *handle,const int64_t *input,int64_t *output,char *error,uint64_t cap) {
    @autoreleasepool {
        PRGPU *p=(__bridge PRGPU *)handle;
        memcpy(p->buffers[13].contents,input,(size_t)p->nf*8);
        id<MTLCommandBuffer> cb=[p->queue commandBuffer];cb.label=@"Packed ReGLU tick";
        id<MTLBlitCommandEncoder> blit=[cb blitCommandEncoder];
        [blit fillBuffer:p->buffers[12] range:NSMakeRange(0,(NSUInteger)p->nw*8) value:0];
        [blit fillBuffer:p->buffers[15] range:NSMakeRange(0,4) value:255];[blit endEncoding];
        id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
        for(int i=0;i<16;++i)[enc setBuffer:p->buffers[i] offset:0 atIndex:i];
        [enc setBuffer:p->gpuOffsets offset:0 atIndex:17];
        dispatch(enc,p->initConstants,0,p->nc);dispatch(enc,p->initInputs,0,p->nf);
        for(uint32_t d=0;d<p->levels;) {
            if(p->offsets[d+1]-p->offsets[d]>512) {
                dispatch(enc,p->gatePipe,p->offsets[d],p->offsets[d+1]-p->offsets[d]);++d;
            } else {
                uint32_t start=d;
                while(d<p->levels && p->offsets[d+1]-p->offsets[d]<=512)++d;
                uint32_t span[2]={start,d-start};[enc setComputePipelineState:p->narrowPipe];
                [enc setBytes:span length:sizeof(span) atIndex:16];
                [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(MIN(256,p->narrowPipe.maxTotalThreadsPerThreadgroup),1,1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }
        dispatch(enc,p->gather,0,p->ny);[enc endEncoding];[cb commit];[cb waitUntilCompleted];
        ++p->submissions;p->gpuSeconds=cb.GPUEndTime-cb.GPUStartTime;
        if(cb.status!=MTLCommandBufferStatusCompleted){message(error,cap,cb.error.localizedDescription?:@"Metal command failed");return -1;}
        uint32_t status=*(uint32_t *)p->buffers[15].contents;
        if(status!=UINT32_MAX)return (int)(status%3)+1;
        memcpy(output,p->buffers[14].contents,(size_t)p->ny*8);return 0;
    }
}

void prg_info(void *handle,uint64_t *stats,double *seconds,char *name,uint64_t cap) {
    PRGPU *p=(__bridge PRGPU *)handle;
    stats[0]=p->levels;stats[1]=p->submissions;stats[2]=p->gpuOffsets.length;
    for(int i=0;i<16;++i)stats[2]+=p->buffers[i].length;
    stats[3]=(uint64_t)p->no*4+((uint64_t)p->levels+1)*4;
    *seconds=p->gpuSeconds;message(name,cap,p->device.name);
}
void prg_free(void *handle) {if(handle){id object=CFBridgingRelease(handle);(void)object;}}
