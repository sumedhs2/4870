/* Same deterministic INT8 bottleneck and CHW layout as the four-lane
 * Team 3 benchmark. The mesh uses DMA to load HWC convolution tiles. */
enum { MOBILE_SIDE=14, MOBILE_PADDED=16, MOBILE_CHANNELS=24, MOBILE_EXPANDED=144,
       MOBILE_PIXELS=MOBILE_SIDE*MOBILE_SIDE, MOBILE_BYTES=MOBILE_PIXELS*MOBILE_CHANNELS };

struct mobile_layer {
 int side, channels, outputs, kernel, shift, relu, depthwise;
 const int8_t *weights;
};

static int8_t mobile_input[MOBILE_BYTES], mobile_cpu[MOBILE_BYTES], mobile_fpga[MOBILE_BYTES];
static int8_t mobile_wide[MOBILE_EXPANDED*MOBILE_PIXELS];
static int8_t mobile_padding[MOBILE_EXPANDED*MOBILE_PADDED*MOBILE_PADDED];
static int8_t mobile_expansion_weights[MOBILE_CHANNELS*MOBILE_EXPANDED];
static int8_t mobile_depthwise_weights[9*MOBILE_EXPANDED];
static int8_t mobile_projection_weights[MOBILE_CHANNELS*MOBILE_EXPANDED];
static int8_t mobile_biases[MOBILE_EXPANDED];

static int8_t mobile_fixture(unsigned index,unsigned seed){
 uint32_t value=index+seed;
 value=(value^(value>>16))*0x7feb352du;
 value=(value^(value>>15))*0x846ca68bu;
 return (int8_t)((int)((value^(value>>16))%13u)-6);
}

static void mobile_initialize(void){
 for(unsigned i=0;i<MOBILE_BYTES;++i) mobile_input[i]=mobile_fixture(i,1);
 for(unsigned i=0;i<MOBILE_CHANNELS*MOBILE_EXPANDED;++i){
  mobile_expansion_weights[i]=mobile_fixture(i,17);
  mobile_projection_weights[i]=mobile_fixture(i,47);
 }
 for(unsigned i=0;i<9*MOBILE_EXPANDED;++i) mobile_depthwise_weights[i]=mobile_fixture(i,89);
 for(unsigned i=0;i<MOBILE_EXPANDED;++i) mobile_biases[i]=mobile_fixture(i,131);
}

static int mobile_weight(const struct mobile_layer *layer,int position,int in_ch,int out_ch){
 if(layer->depthwise)
  return in_ch==out_ch ? layer->weights[position*layer->channels+in_ch] : 0;
 return layer->weights[(position*layer->channels+in_ch)*layer->outputs+out_ch];
}

static int8_t mobile_postprocess(const struct mobile_layer *layer,int32_t raw){
 const int scale=1<<layer->shift;
 const int32_t biased=raw+scale/2;
 const int32_t value=biased<0 ? -((-biased+scale-1)/scale) : biased/scale;
 if(layer->relu && value>48) return 48;
 if(layer->relu && value<0) return 0;
 return clamp8(value);
}

static int mobile_cpu_layer(const struct mobile_layer *layer,const int8_t *input,int8_t *out){
 const int out_side=layer->side-layer->kernel+1;
 for(int oc=0;oc<layer->outputs;++oc){
  const int first=layer->depthwise?oc:0;
  const int end=layer->depthwise?oc+1:layer->channels;
  for(int y=0;y<out_side;++y)
   for(int x=0;x<out_side;++x){
    int32_t sum=mobile_biases[oc];
    for(int c=first;c<end;++c)
     for(int ky=0;ky<layer->kernel;++ky)
      for(int kx=0;kx<layer->kernel;++kx){
       const int addr=(c*layer->side+y+ky)*layer->side+x+kx;
       sum+=input[addr]*mobile_weight(layer,ky*layer->kernel+kx,c,oc);
      }
    out[(oc*out_side+y)*out_side+x]=mobile_postprocess(layer,sum);
   }
 }
 return 1;
}

static int mobile_mesh_layer(const struct mobile_layer *layer,const int8_t *input,int8_t *out){
 const int in_plane=layer->side*layer->side;
 const int out_side=layer->side-layer->kernel+1;
 const int out_plane=out_side*out_side;
 const int area=layer->kernel*layer->kernel;
 const int capacity=MAX_CORE_INPUT/in_plane;
 const int tap_capacity=MAX_TAPS/area;
 const int max_inputs=capacity<tap_capacity?capacity:tap_capacity;
 const int group_limit=layer->depthwise?4:MAX_OUTC;
 if(max_inputs<=0 || out_plane>MAX_PIXELS) return 0;

 for(int oc=0;oc<layer->outputs;oc+=group_limit){
  const int remaining=layer->outputs-oc;
  const int width=remaining<group_limit?remaining:group_limit;
  // Depthwise groups are independent. The four-channel tile carries
  // only the diagonal connections, with zeros for the other channels.
  const int start=layer->depthwise?oc:0;
  const int end=layer->depthwise?oc+width:layer->channels;
  for(int first=start;first<end;first+=max_inputs){
   const int available=end-first;
   const int count=available<max_inputs?available:max_inputs;

   for(int position=0;position<area;++position)
    for(int c=0;c<count;++c)
     for(int lane=0;lane<16;++lane)
      tx_words[(position*count+c)*16+lane]=lane<width
       ? (uint32_t)mobile_weight(layer,position,first+c,oc+lane) : 0;
   if(!dma_send(INT8_DMA_WEIGHT,area*count*16)) return 0;
   for(int lane=0;lane<16;++lane)
    tx_words[lane]=(first==start && lane<width)?(uint32_t)mobile_biases[oc+lane]:0;
   if(!dma_send(INT8_DMA_BIAS,16)) return 0;

   for(int p=0;p<in_plane;++p)
    for(int c=0;c<count;++c)
     tx_words[p*count+c]=(uint32_t)input[(first+c)*in_plane+p];
   if(!dma_send(INT8_DMA_INPUT,in_plane*count)) return 0;

   WR8(INT8_H,layer->side);
   WR8(INT8_W,layer->side);
   WR8(INT8_CIN,count);
   WR8(INT8_COUT,width);
   WR8(INT8_KH,layer->kernel);
   WR8(INT8_KW,layer->kernel);
   WR8(INT8_CTRL,INT8_CMD_START|(first==start?0:INT8_CMD_ACCUMULATE));
   if(!poll_core(8)) return 0;
  }
  if(!dma_receive(width,out_plane*width)) return 0;
  for(int p=0;p<out_plane;++p)
   for(int lane=0;lane<width;++lane)
    out[(oc+lane)*out_plane+p]=mobile_postprocess(layer,(int32_t)rx_words[p*width+lane]);
 }
 return 1;
}

typedef int (*mobile_layer_fn)(const struct mobile_layer *,const int8_t *,int8_t *);

static int mobile_block(mobile_layer_fn run,int8_t *out){
 const struct mobile_layer expansion={MOBILE_SIDE,MOBILE_CHANNELS,MOBILE_EXPANDED,
                                       1,3,1,0,mobile_expansion_weights};
 const struct mobile_layer depthwise={MOBILE_PADDED,MOBILE_EXPANDED,MOBILE_EXPANDED,
                                       3,2,1,1,mobile_depthwise_weights};
 const struct mobile_layer projection={MOBILE_SIDE,MOBILE_EXPANDED,MOBILE_CHANNELS,
                                        1,4,0,0,mobile_projection_weights};
 if(!run(&expansion,mobile_input,mobile_wide)) return 0;
 memset(mobile_padding,0,sizeof(mobile_padding));
 for(int c=0;c<MOBILE_EXPANDED;++c)
  for(int y=0;y<MOBILE_SIDE;++y)
   memcpy(mobile_padding+(c*MOBILE_PADDED+y+1)*MOBILE_PADDED+1,
          mobile_wide+(c*MOBILE_SIDE+y)*MOBILE_SIDE,MOBILE_SIDE);
 if(!run(&depthwise,mobile_padding,mobile_wide)) return 0;
 if(!run(&projection,mobile_wide,out)) return 0;
 for(int i=0;i<MOBILE_BYTES;++i) out[i]=clamp8(out[i]+mobile_input[i]);
 return 1;
}
