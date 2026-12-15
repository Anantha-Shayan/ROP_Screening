# Data report

## Shenzhen (train / val / test)

Images per class and split:

```
split    train  val  test
label                    
normal     169   33    34
early      180   37    36
stage3     185   37    37
treated    244   49    49
```

Infants: total 482, train 344, val 70, test 68

Per class:

```
         images  infants  mean_ga_weeks  mean_bw_g
label                                             
normal      236      130           30.1     1420.8
early       253      158           28.5     1179.6
stage3      259      161           28.6     1152.3
treated     342      163           28.8     1173.9
```

Missing birth weight: 1 image(s); missing gestational age: 0

## HVDROPDB (external test)

```
camera  neo  retcam
label              
normal   50      49
rop      15      49
```

## Dropped

```
dataset   reason                                
hvdropdb  conflicting labels for identical image     2
          exact duplicate                           20
shenzhen  conflicting labels for identical image     4
          exact duplicate                            5
```
