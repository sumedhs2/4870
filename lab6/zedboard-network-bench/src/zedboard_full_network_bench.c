/*
 * CprE 4870/5870 Lab 6: full FP32 toy-network inference on ZedBoard.
 *
 * This experiment varies ONLY the Conv2 implementation. All other layers
 * remain identical, using reordered scalar convolution, max pool, and dense.
 * Thus end-to-end differences can be attributed to Conv2.
 *
 * All weights and image are loaded from the EXISTING data/ directory uploaded
 * through scripts/upload_data + scripts/file_transfer_vitis before timing. 100 measured
 * inferences + one warmup for each configuration. Single CPU core; no PL DMA.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef HOST_TEST
# include <stdlib.h>
# include <time.h>
# define COUNTS_PER_SECOND 1000000000ULL
static const char *data_dir=".";
static uint64_t ticks(void) { struct timespec ts; timespec_get(&ts,TIME_UTC);
    return (uint64_t)ts.tv_sec*1000000000ULL+(uint64_t)ts.tv_nsec; }
static int read_exact(const char *name,float *p,unsigned n) {
    char path[1024]; if (snprintf(path,sizeof(path),"%s/%s",data_dir,name)>=(int)sizeof(path))return 0;
    FILE *f=fopen(path,"rb"); if(!f){fprintf(stderr,"Missing %s\n",path);return 0;}
    unsigned got=(unsigned)fread(p,sizeof(float),n,f); int extra=fgetc(f); fclose(f);
    return (got==n && extra==EOF);
}
#else
# include "ff.h"
# include "xtime_l.h"
static FATFS fs;
static uint64_t ticks(void) { XTime t; XTime_GetTime(&t); return (uint64_t)t; }
static int read_exact(const char *name,float *p,unsigned n) {
    char path[160]; FIL f; UINT got=0; const UINT want=n*sizeof(float);
    /* Match original ML.cpp: Path basePath("data") and f_mount(&fatfs,"/",1).
     * The lab HTTP transfer server puts files under data/, not the SD root. */
    if (snprintf(path,sizeof(path),"data/%s",name)>=(int)sizeof(path)) {
        printf("ERROR path too long: %s\r\n",name);return 0;
    }
    FRESULT open_rc=f_open(&f,path,FA_READ);
    if(open_rc!=FR_OK){printf("Missing %s (FatFs=%d)\r\n",path,(int)open_rc);return 0;}
    FRESULT rc=f_read(&f,p,want,&got); f_close(&f);
    if(rc!=FR_OK || got!=want){printf("Bad SD read: %s\r\n",path);return 0;}
    return 1;
}
#endif
#ifndef TEST_RUNS
# define TEST_RUNS 100
#endif
#define MAX_FM 115200u
#define TILE_MAX 32u
#define D1IN 2048u
#define D1OUT 256u
#define D2OUT 200u

static float img_saved[64*64*3];
static float fm0[MAX_FM],fm1[MAX_FM];
static float tile_acc[TILE_MAX*TILE_MAX*32];
static float ref_last[D2OUT],baseline_last[D2OUT];
static volatile uint32_t audit_sink;
static float w1[5*5*3*32],b1[32];
static float w2[5*5*32*32],b2[32];
static float w3[3*3*32*64],b3[64];
static float w4[3*3*64*64],b4[64];
static float w5[3*3*64*64],b5[64];
static float w6[3*3*64*128],b6[128];
static float wd1[D1IN*D1OUT],bd1[D1OUT];
static float wd2[D1OUT*D2OUT],bd2[D2OUT];

static float relu(float x){return x>0.0f?x:0.0f;}

/* Reordered scalar convolution, generic for all non-Conv2 layers. */
static void conv_reordered(const float *x, float *out, const float *w,const float *b,
                           unsigned H,unsigned W,unsigned C,unsigned R,unsigned S,unsigned M) {
    const unsigned OH=H-R+1u, OW=W-S+1u;
    float acc[128];
    for(unsigned p=0;p<OH;++p)for(unsigned q=0;q<OW;++q){
        for(unsigned m=0;m<M;++m)acc[m]=b[m];
        for(unsigned r=0;r<R;++r)for(unsigned s=0;s<S;++s)for(unsigned c=0;c<C;++c){
            const float v=x[((p+r)*W+(q+s))*C+c];
            const float *wr=&w[((r*S+s)*C+c)*M];
            for(unsigned m=0;m<M;++m)acc[m]+=v*wr[m];
        }
        for(unsigned m=0;m<M;++m)out[(p*OW+q)*M+m]=relu(acc[m]);
    }
}

/* Original Conv2 FP32 computation loop order p,q,m,c,r,s. */
static void conv2_naive(const float *x,float *out){
    for(unsigned p=0;p<56;++p)for(unsigned q=0;q<56;++q)for(unsigned m=0;m<32;++m){
        float sum=b2[m];
        for(unsigned c=0;c<32;++c)for(unsigned r=0;r<5;++r)for(unsigned s=0;s<5;++s)
            sum+=x[((p+r)*60+(q+s))*32+c]*w2[((r*5+s)*32+c)*32+m];
        out[(p*56+q)*32+m]=relu(sum);
    }
}

static void conv2_tile(const float *x,float *out,unsigned t){
    for(unsigned p0=0;p0<56;p0+=t)for(unsigned q0=0;q0<56;q0+=t){
        unsigned hp=(p0+t<=56)?t:56-p0, wq=(q0+t<=56)?t:56-q0;
        for(unsigned ip=0;ip<hp;++ip)for(unsigned iq=0;iq<wq;++iq)
            for(unsigned m=0;m<32;++m)tile_acc[(ip*t+iq)*32+m]=b2[m];
        for(unsigned r=0;r<5;++r)for(unsigned s=0;s<5;++s)for(unsigned c=0;c<32;++c){
            const float *wr=&w2[((r*5+s)*32+c)*32];
            for(unsigned ip=0;ip<hp;++ip)for(unsigned iq=0;iq<wq;++iq){
                const float v=x[(((p0+ip+r)*60+(q0+iq+s))*32)+c];
                float *a=&tile_acc[(ip*t+iq)*32];
                for(unsigned m=0;m<32;++m)a[m]+=v*wr[m];
            }
        }
        for(unsigned ip=0;ip<hp;++ip)for(unsigned iq=0;iq<wq;++iq)
            for(unsigned m=0;m<32;++m)
                out[((p0+ip)*56+q0+iq)*32+m]=relu(tile_acc[(ip*t+iq)*32+m]);
    }
}

static void pool2(const float *x,float *out,unsigned H,unsigned W,unsigned C){
    for(unsigned p=0;p<H/2;++p)for(unsigned q=0;q<W/2;++q)for(unsigned c=0;c<C;++c){
        float v=-INFINITY;
        for(unsigned r=0;r<2;++r)for(unsigned s=0;s<2;++s){
            const float a=x[((2*p+r)*W+2*q+s)*C+c];if(a>v)v=a;
        }
        out[(p*(W/2)+q)*C+c]=v;
    }
}

static void dense(const float *x,float *out,const float *w,const float *b,unsigned N,unsigned M,int activation){
    /* Exact fp32 dot-product order of the original scalar Dense implementation */
    for(unsigned m=0;m<M;++m){
        float v=b[m];for(unsigned i=0;i<N;++i)v+=x[i]*w[i*M+m];
        out[m]=(activation==1)?relu(v):v;
    }
    if(activation==2){
        float mx=-INFINITY,den=0.0f;
        for(unsigned m=0;m<M;++m)if(out[m]>mx)mx=out[m];
        for(unsigned m=0;m<M;++m){out[m]=expf(out[m]-mx);den+=out[m];}
        for(unsigned m=0;m<M;++m)out[m]/=den;
    }
}

/* mode 0 = Conv2 naive; 1 = Conv2 reordered; 2 = Conv2 tiled. */
static void network(unsigned mode,unsigned tile){
    /* Keep the input image read-only throughout all timed inferences. */
    conv_reordered(img_saved,fm1,w1,b1,64,64,3,5,5,32);          /* conv1 */
    if(mode==0)conv2_naive(fm1,fm0);
    else if(mode==1)conv_reordered(fm1,fm0,w2,b2,60,60,32,5,5,32);
    else conv2_tile(fm1,fm0,tile);
    pool2(fm0,fm1,56,56,32);                                /* pool1 */
    conv_reordered(fm1,fm0,w3,b3,28,28,32,3,3,64);          /* conv3 */
    conv_reordered(fm0,fm1,w4,b4,26,26,64,3,3,64);          /* conv4 */
    pool2(fm1,fm0,24,24,64);                                /* pool2 */
    conv_reordered(fm0,fm1,w5,b5,12,12,64,3,3,64);          /* conv5 */
    conv_reordered(fm1,fm0,w6,b6,10,10,64,3,3,128);         /* conv6 */
    pool2(fm0,fm1,8,8,128);                                 /* pool3 */
    dense(fm1,fm0,wd1,bd1,D1IN,D1OUT,1);                    /* dense1 ReLU */
    dense(fm0,fm1,wd2,bd2,D1OUT,D2OUT,2);                   /* dense2 Softmax */
}



static int initialize(void){
#define R(N,P) do{if(!read_exact(N,P,(unsigned)(sizeof(P)/sizeof(float))))return 0;}while(0)
    R("image_0.bin",img_saved);R("model/conv1_weights.bin",w1);R("model/conv1_biases.bin",b1);
    R("model/conv2_weights.bin",w2);R("model/conv2_biases.bin",b2);R("model/conv3_weights.bin",w3);R("model/conv3_biases.bin",b3);
    R("model/conv4_weights.bin",w4);R("model/conv4_biases.bin",b4);R("model/conv5_weights.bin",w5);R("model/conv5_biases.bin",b5);
    R("model/conv6_weights.bin",w6);R("model/conv6_biases.bin",b6);R("model/dense1_weights.bin",wd1);R("model/dense1_biases.bin",bd1);
    R("model/dense2_weights.bin",wd2);R("model/dense2_biases.bin",bd2);R("image_0_data/layer_11_output.bin",ref_last);
#undef R
    return 1;
}

static float maxdiff(const float *a,const float *b){
    float max=0.0f;for(unsigned i=0;i<D2OUT;++i){
        float d=fabsf(a[i]-b[i]);if(!isfinite(d))return INFINITY;
        if(d>max)max=d;
    }return max;
}
static unsigned scaled(float x){if(!isfinite(x)||x>=4294.0f)return UINT32_MAX;
    return (unsigned)(x*1000000.0f+0.5f);}
static void measure(const char *name,unsigned mode,unsigned t){
    network(mode,t);
    float err_base=maxdiff(fm1,baseline_last),err_ref=maxdiff(fm1,ref_last);
    if(!isfinite(err_base)||!isfinite(err_ref)){printf("ERROR nonfinite %s\r\n",name);return;}
    uint64_t total=0,min=UINT64_MAX;
    for(unsigned n=0;n<TEST_RUNS;++n){
        uint64_t before=ticks();network(mode,t);uint64_t after=ticks();
        uint64_t delta=after-before;total+=delta;if(delta<min)min=delta;
        audit_sink ^= (unsigned)(fabsf(fm1[n%D2OUT])*1000000.0f);
    }
    const unsigned meanus=(unsigned)((total/TEST_RUNS)*1000000ULL/COUNTS_PER_SECOND);
    const unsigned minus=(unsigned)(min*1000000ULL/COUNTS_PER_SECOND);
    printf("RESULT_FULL,%s,%lu,%u,%lu,%lu,%lu,%lu\r\n",name,(unsigned long)t,
           (unsigned)TEST_RUNS,(unsigned long)meanus,(unsigned long)minus,
           (unsigned long)scaled(err_base),(unsigned long)scaled(err_ref));
}
int main(int argc,char **argv){
#ifdef HOST_TEST
    if(argc>1)data_dir=argv[1];
#else
    (void)argc;(void)argv;
    if(f_mount(&fs,"/",1)!=FR_OK){printf("ERROR mount failed (FatFs)\r\n");return 1;}
#endif
    printf("LAB6 ZEDBOARD FULL NETWORK FP32 | Conv2 variants | %u timed inferences + warmup\r\n",(unsigned)TEST_RUNS);
    if(!initialize()){printf("ERROR required dataset incomplete\r\n");return 2;}
    network(0,0);
    memcpy(baseline_last,fm1,sizeof(baseline_last));
    printf("REFERENCE_CHECK,full_naive_vs_saved_output_error_x1e6,%lu\r\n",
           (unsigned long)scaled(maxdiff(baseline_last,ref_last)));
    printf("RESULT_HEADER,mode,tile,runs,mean_us,min_us,max_error_vs_naive_x1e6,max_error_vs_saved_x1e6\r\n");
    measure("naive",0,0);
    measure("reordered",1,0);
    const unsigned sizes[]={2,4,8,16,32};
    for(unsigned i=0;i<sizeof(sizes)/sizeof(sizes[0]);++i)measure("tiled",2,sizes[i]);
    printf("DONE,full_network_completed,audit=%lu\r\n",(unsigned long)audit_sink);
    return 0;
}
