The first application I have played around with is the [HPCG](http://www.hpcg-benchmark.org) implementation that has been [optimised for GPUs by NVIDIA](https://www.hpcg-benchmark.org/software/index.html), mostly because they have some precompiled binaries that make getting started easier.

## Environment

First of all the environment set up I am testing on is a [DGX1](https://www.nvidia.com/en-us/data-center/dgx-1/) server, with [V100 GPUs](https://www.nvidia.com/en-us/data-center/tesla-v100/). These are on the [CSIRO Bracewell](https://confluence.csiro.au/display/SC/CSIRO+Accelerator+Cluster+-+Bracewell) cluster so the environment specification below will be slightly different on the Dell box, but still similar.

The [HPCG binary](https://www.hpcg-benchmark.org/software/view.html?id=254) has relatively few dependancies, so to run the application I only had to load two modules:

```shell
module load cuda/9.0.176
module load openmpi/1.10.7-gcc
```

And as I'll describe below I am also using Python to perform some optimisation so I also loaded the Python module:

```shell
module load python/3.6.5
```

I am using a couple of third party Python packages that I will outline in the next section, but just to set up the Python environment we just need to create a virtualenv and pip install the packages

```shell
virtualenv hpcg
source hpcg/bin/activate
pip install jinja2 hyperopt
```

## Optimisation

So as you might have noted above, I am just playing around with the [hyperopt](http://hyperopt.github.io/hyperopt/) package. This is a package that seems to have grand designs but is probably not quite at delivering everything they want to at the moment. Still, it is pretty easy to set up, and is enough to run some quick optimisation runs on HPCG.

Hyperopt current supports two kinds of parameter search algorithms: random search and Tree of Parzen Estimators (TPE), [[Bergstra2011](https://papers.nips.cc/paper/4443-algorithms-for-hyper-parameter-optimization)][[Bergstra2013](http://proceedings.mlr.press/v28/bergstra13.pdf)]. The results I show below were obtained using the TPE optimiser which is trying to be a little smarter than purely random.

The other third-party Python package I have used is the [Jinja2](http://jinja.pocoo.org/docs/2.10/) package. Jinja2 is a nice package for templating. This makes it easy to write the hyper-parameters chosen by Hyperopt into the `HPCG.dat` file.

### Hyperopt

Okay lets get into the code. So, like I said the optimisation is made pretty easy by Hyperopt. A simple optimisation script looks something like:

```python
from hyperopt import hp, tpe, fmin

def main():
    search_variable = hp.uniform("test_variable", -10, 10)

    best = fmin(fn=test_function,
                space=search_variable,
                algo=tpe.suggest,
                max_evals=100,
               )

    print(best)

def test_function(test_variable):
    return test_variable ** 2

if __name__ == '__main__':
    main()

```

This script simply defines a search domain for a single variable and then optimises a simple quadratic function within that domain. You can see we are passing the tpe optimisation algorithm as well as a number of steps, 100, to optimise for into the `fmin` function. Finally we print best parameter choice encountered during the optimisation.

### Jinja2

Jinja2 is a templating package that we can use to produce the config file we need for the HPCG executable. Jinja2 lets us write a template file with some optional parameters that can be updated at run time. This means we can programmatically write a config file based upon the parameters chosen by hyperopt. Below is an example script that uses Jinja2 to fill out a template:

```python
from jinja2 import FileSystemLoader, Environment

TEMPLATE_FILE = "template.txt"
HPCG_CONFIG_FILE = "hpcg.dat"

TEST_SIZE = 32

def main():
    templateLoader = FileSystemLoader(searchpath="./")
    templateEnv = Environment(loader=templateLoader)
    template = templateEnv.get_template(TEMPLATE_FILE)
    output_text = template.render(dimx=TEST_SIZE,
                                  dimy=TEST_SIZE,
                                  dimz=TEST_SIZE)

    with open(HPCG_CONFIG_FILE, "w") as file_handle:
        file_handle.write(output_text)

if __name__ == '__main__':
    main()

```

And here's the template file (you simply denote a parameter with the `{{}}`):

```
HPCG benchmark input file
Sandia National Laboratories; University of Tennessee, Knoxville
{{ dimx }} {{ dimy }} {{ dimz }}
60
```

Finally below is the output file written at the end of the script:

```
HPCG benchmark input file
Sandia National Laboratories; University of Tennessee, Knoxville
32 32 32
60
```

## Results

I optimised the GFLOPS produced by the NVIDA HPCG V100 binary by searching over the number of GPUs and problem size (I kept the size of each dimension equal). The output of this optimisation is below, the red dot in the plot is the one that was found to produce the highest performance (i.e. the most GFLOP/s).

![HPCG performance plot](https://github.com/muscct/optimisation/blob/master/hpcg/scatter.png)

Just a final implementation note, I used the `check_output` from the `subprocess` module in Python. I then piped the output into a Python object and parsed the output knowing specifically where the GFLOP/s are printed in the output. Looking at the output now, successful runs of the HPCG binary also write the output to file, which might be easier to parse.