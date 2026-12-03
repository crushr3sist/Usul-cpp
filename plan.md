okay so what happens when im using gpu is that, i need to compile the pipeline eveyr single time. 
the way i fix this is to compile it ahead of time, as soon as we're compiled. 

then we use a hashmap to then access the operators, so then when our operator overload does work, it'll be done via the hashmap
the hashmap will be populated via the usul header, as soon as its imported, we're going to call a function
the function will compile all of the pipelines, it'll take a few seconds, and then we can just utilise them. 

the pipelines are based around 

1. CPU RAM  - input tensors A and B
2. upload A and B
3. GPU VRAM - allocate bufers, compile pipeline, execute dot product
4. download result
5. CPU RAM - construct output tensor
   
