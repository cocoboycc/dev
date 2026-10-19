import numpy as np
import matplotlib.pyplot as plt
import threading 
from timeit import default_timer as timer
def calc_exp(x,h): 
    epsilon= (x+h)/2
    result = (np.exp(x+h)- np.exp(x))/h - np.exp(epsilon)* h /2
    return result
#print (calc_exp(0,0.0000000000001))

def cartesian_product(values, d):
    # Base case: with 0 dimensions there is exactly one point, the empty tuple
    if d == 0:
        return [()]

    # Build all combinations that are one dimension shorter
    shorter_points = cartesian_product(values, d - 1)

    # Put every value in front of every shorter combination
    all_points = []
    for v in values:
        for rest in shorter_points:
            new_point = (v,) + rest
            all_points.append(new_point)

    return all_points

# approximation of d-dimensional integral with Riemann sum on the unit cube [0,1]^d 

def riemann_sum(f, d, m):
    n = m**d
    x_values = [(i + 0.5) / m for i in range(m)]   # midpoints in one dimension

    points = cartesian_product(x_values, d)        # all n points, each a d-tuple

    integral = 0
    for point in points:
        integral += f(*point)                      # unpack tuple into x, y, z
    return integral / n

def f(x, y, z):
    return x * y * 2*z

start= timer()
print(riemann_sum(f, 3, 100))
end= timer()
print ("Time taken for Riemann sum: ", end-start)

def eval_function(f, points, results, index_start, index_end):
    for i in range(index_start, index_end):
        results[i] = f(*points[i])

def monte_carlo_integral(f,dim, a,b,N,numthreads=5): 
    start= timer()
    points= np.random.rand(N,dim)
    points_scaled= points * (b-a)+a

    integral=0
    if (numthreads>1 and N>numthreads): 

        threads=[]
        results= np.zeros(N)
        for i in range(numthreads):
            index_start = i * N // numthreads
            index_end = (i + 1) * N // numthreads
            t = threading.Thread(target=eval_function, args=(f, points_scaled, results, index_start, index_end))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        integral = np.sum(results)

    else:
        for point in points_scaled:
            integral += f(*point)

    integral= integral/N * (b-a)**dim
    end= timer()
    print ("Time taken for Monte Carlo integral: ", end-start)
    return integral
test_function_montec_carlo= lambda x,y,z: x*y*2*z
print(monte_carlo_integral(test_function_montec_carlo,3,0,1,10000))
print(monte_carlo_integral(test_function_montec_carlo,3,0,1,100000, numthreads=0))
