import numpy as np
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import time


def length(v):
    return np.linalg.norm(v, axis=1)

class Cloth:
    def __init__(self, nx=20, ny=12, spacing=0.1, mass=0.1,
                 k_struct=50.0, k_shear=50.0, k_bend=20.0, kd=1.0,
                 gravity=np.array([0.0, -9.82, 0.0]), integrator="explicit", pinned=None, wind_velocity=np.array([0.0, 0.0, 1.0]),
                 air_density=1.2, drag_coeff=1.2, position=np.array([0.0, 1.0, 0.0]), air_drag_coeff=0.3):

        self.nx, self.ny = nx, ny
        self.N = nx * ny
        self.spacing = spacing
        self.mass = mass
        self.k_struct = k_struct
        self.k_shear = k_shear
        self.k_bend = k_bend
        self.kd = kd
        self.gravity = gravity
        self.integrator = integrator
        self.wind_velocity = wind_velocity
        self.air_density = air_density
        self.drag_coeff = drag_coeff
        self.air_drag_coeff = air_drag_coeff

        self.x = np.zeros((self.N, 3), dtype=float)
        self.v = np.zeros_like(self.x)

        self.pinned = np.zeros(self.N, dtype=bool)

        for j in range(ny):
            for i in range(nx):
                idx = self._idx(i, j)
                self.x[idx] = np.array([ (i - (nx-1)/2) * spacing, 1.0, (j - (ny-1)/2) * spacing ])
                
        self.x += position
        self.springs = []
        self._make_springs()
        if pinned:
            for (i,j) in pinned:
                self.pinned[self._idx(i,j)] = True
                
        self.faces = self.build_faces()
        
        
        self.a_prev = np.zeros_like(self.x)

        if self.integrator == "verlet":
            F0 = self.compute_forces()
            self.a_prev = F0 / self.mass

    def _idx(self, i, j):
        return j * self.nx + i

    def _make_springs(self):
        nx, ny, s = self.nx, self.ny, self.spacing
        # structural (neighbor) springs
        for j in range(ny):
            for i in range(nx):
                a = self._idx(i,j)
                # right
                if i+1 < nx:
                    b = self._idx(i+1, j)
                    self.springs.append((a,b, s, 'struct'))
                # down
                if j+1 < ny:
                    b = self._idx(i, j+1)
                    self.springs.append((a,b, s, 'struct'))
                # shear (diagonals)
                if i+1 < nx and j+1 < ny:
                    b = self._idx(i+1, j+1)
                    self.springs.append((a,b, s*np.sqrt(2), 'shear'))
                if i-1 >= 0 and j+1 < ny:
                    b = self._idx(i-1, j+1)
                    self.springs.append((a,b, s*np.sqrt(2), 'shear'))
                # bend (two-away springs)
                if i+2 < nx:
                    b = self._idx(i+2, j)
                    self.springs.append((a,b, 2*s, 'bend'))
                if j+2 < ny:
                    b = self._idx(i, j+2)
                    self.springs.append((a,b, 2*s, 'bend'))

    def compute_forces(self):
        N = self.N
        F = np.zeros((N,3), dtype=float)

        # gravity
        F += self.mass * self.gravity
        
        # v_rel_air = self.v - self.wind_velocity
        # F += -self.air_drag_coeff * v_rel_air

        # spring forces
        for (a,b,rest,k_type) in self.springs:
            pa = self.x[a]; pb = self.x[b]
            va = self.v[a]; vb = self.v[b]
            delta = pa - pb
            dist = np.linalg.norm(delta)
            if dist == 0:
                continue
            dir_vec = delta / dist

            if k_type == 'struct':
                k = self.k_struct
            elif k_type == 'shear':
                k = self.k_shear
            else:
                k = self.k_bend
            fs_mag = -k * (dist - rest)
            rel_v = va - vb
            fd_mag = -self.kd * np.dot(rel_v, dir_vec)
            total_mag = fs_mag + fd_mag
            f = total_mag * dir_vec
            F[a] += f
            F[b] -= f

        self.apply_wind_forces(F)
        
        return F
    
    def compute_energy(self):
        # kinetic energy
        KE = 0.5 * self.mass * np.sum(np.sum(self.v**2, axis=1))

        # gravitational
        PEg = np.sum(self.mass * self.gravity[1] * self.x[:,1] * (-1)) 

        # spring elastic energy
        PEs = 0.0
        for (a, b, rest, k_type) in self.springs:
            pa = self.x[a]
            pb = self.x[b]
            dist = np.linalg.norm(pa - pb)
            if k_type == "struct":
                k = self.k_struct
            elif k_type == "shear":
                k = self.k_shear
            else:
                k = self.k_bend

            PEs += 0.5 * k * (dist - rest)**2

        return KE + PEg + PEs
    
    def apply_wind_forces(self, F):
        for face in self.faces:
            i, j, k = face

            p0, p1, p2 = self.x[i], self.x[j], self.x[k]
            v0, v1, v2 = self.v[i], self.v[j], self.v[k]

            e1 = p1 - p0
            e2 = p2 - p0
            normal = np.cross(e1, e2)
            area = 0.5 * np.linalg.norm(normal)

            if area < 1e-8:
                continue

            n = normal / np.linalg.norm(normal)

            v_tri = (v0 + v1 + v2) / 3.0

            v_rel = self.wind_velocity - v_tri
            v_n = np.dot(v_rel, n)

            force_mag = 0.5 * self.air_density * self.drag_coeff * area * v_n * abs(v_n)
            F_wind = force_mag * n

            F[i] += F_wind / 3
            F[j] += F_wind / 3
            F[k] += F_wind / 3


    
    def build_faces(self):
        faces = []
        for j in range(self.ny - 1):
            for i in range(self.nx - 1):
                a = self._idx(i, j)
                b = self._idx(i+1, j)
                c = self._idx(i, j+1)
                d = self._idx(i+1, j+1)

                faces.append([a, b, c])
                faces.append([b, d, c])
        return np.array(faces, dtype=int)
    
    def _accel_from_state(self, x, v):
        x0 = self.x
        v0 = self.v

        self.x = x
        self.v = v
        F = self.compute_forces()
        a = F / self.mass

        self.x = x0
        self.v = v0
        return a



    def step(self, dt):
        F = self.compute_forces()
        a = F / self.mass
        
        if self.integrator == "explicit":
            self.x += dt * self.v
            self.v += dt * a

        elif self.integrator == "semi_implicit":
            self.v += dt * a
            self.x += dt * self.v
            
        
        elif self.integrator == "verlet":
            self.x += self.v * dt + 0.5 * self.a_prev * dt * dt

            F_new = self.compute_forces()
            a_new = F_new / self.mass

            self.v += 0.5 * (self.a_prev + a_new) * dt

            self.a_prev = a_new.copy()
            
        elif self.integrator == "rk4":
            x0 = self.x.copy()
            v0 = self.v.copy()

            # k1
            a1 = self._accel_from_state(x0, v0)
            k1x = v0
            k1v = a1

            # k2
            x2 = x0 + 0.5 * dt * k1x
            v2 = v0 + 0.5 * dt * k1v
            a2 = self._accel_from_state(x2, v2)
            k2x = v2
            k2v = a2

            # k3
            x3 = x0 + 0.5 * dt * k2x
            v3 = v0 + 0.5 * dt * k2v
            a3 = self._accel_from_state(x3, v3)
            k3x = v3
            k3v = a3

            # k4
            x4 = x0 + dt * k3x
            v4 = v0 + dt * k3v
            a4 = self._accel_from_state(x4, v4)
            k4x = v4
            k4v = a4

            self.x += (dt / 6.0) * (k1x + 2*k2x + 2*k3x + k4x)
            self.v += (dt / 6.0) * (k1v + 2*k2v + 2*k3v + k4v)


        else:
            raise ValueError(f"Unknown integrator: {self.integrator}")

        ground_y = 0.0
        below = self.x[:,1] < ground_y
        if np.any(below):
            self.x[below,1] = ground_y
            self.v[below,1] = 0.0
            if self.integrator == "verlet":
                self.a_prev[below] = 0.0

        if np.any(self.pinned):
            self.v[self.pinned] = 0.0
            if not hasattr(self, 'anchors'):
                self.anchors = self.x.copy()
            self.x[self.pinned] = self.anchors[self.pinned]
            if self.integrator == "verlet":
                self.a_prev[self.pinned] = 0.0
            

def run_demo(integrator="explicit"):
    nx, ny = 18, 12
    cloth = Cloth(nx=nx, ny=ny, spacing=0.08, mass=0.05,
                  k_struct=60, k_shear=60, k_bend=15, kd=1.0,
                  pinned=[(i, 0) for i in range(nx)], integrator=integrator)

    dt = 0.005

    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')

    ax.view_init(elev=30, azim=-60)

    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-0.6, 0.6)
    ax.set_zlim(0.0, 1.5)

    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.set_zlabel("Y") 
    

    faces = cloth.faces

    verts = cloth.x
    verts_disp = verts.copy()
    verts_disp[:, [1, 2]] = verts_disp[:, [2, 1]]
    tris = verts_disp[faces]

    solid_color = [0.8, 0.2, 0.2, 1.0]
    colors = np.tile(solid_color, (faces.shape[0], 1))

    mesh = Poly3DCollection(tris, facecolors=colors, linewidths=0.2, edgecolor="k")
    ax.add_collection3d(mesh)
    
    energy_history = []
    
    wind_X = np.linspace(-0.6, 0.6, 9)
    wind_Z = np.zeros_like(wind_X)
    wind_Y = np.ones_like(wind_X) * 1.2 

    wind_field = ax.quiver(
        wind_X, wind_Z, wind_Y,
        cloth.wind_velocity[0],
        cloth.wind_velocity[2],
        cloth.wind_velocity[1],
        length=0.15,
        normalize=True,
        color="blue",
        alpha=0.6
    )

    FRAMES = 300
    def update(frame):
        nonlocal wind_field
        for _ in range(4):
            cloth.step(dt)
            energy_history.append(cloth.compute_energy())
        
        verts = cloth.x
        verts_disp = verts.copy()
        verts_disp[:, [1, 2]] = verts_disp[:, [2, 1]]

        tris = verts_disp[faces]
        mesh.set_verts(tris)
        mesh.set_facecolors(colors)
        
        wind_field.remove()
        wind_field = ax.quiver(
            wind_X, wind_Z, wind_Y,
            cloth.wind_velocity[0],
            cloth.wind_velocity[2],
            cloth.wind_velocity[1],
            length=0.15,
            normalize=True,
            color="blue",
            alpha=0.6
        )
        

        return mesh, wind_field


    anim = FuncAnimation(fig, update, frames=FRAMES, interval=33, repeat=False)
    plt.show()

    return energy_history

    
def benchmark(integrator, steps=1000):
    nx, ny = 18, 12
    cloth = Cloth(nx=nx, ny=ny, spacing=0.08, mass=0.05,
                  k_struct=60, k_shear=60, k_bend=15, kd=1.0,
                  pinned=[(0,0), (nx-1,0)], integrator=integrator)

    dt = 0.005
    start = time.perf_counter()

    for _ in range(steps):
        cloth.step(dt)

    end = time.perf_counter()
    sim_time = steps * dt
    stop_time = end - start

    print(f"{integrator} stop: {stop_time:.3f} sim/sec: {sim_time / stop_time:.2f}")


if __name__ == "__main__":
    # benchmark("explicit")
    # benchmark("semi_implicit")
    # benchmark("verlet")
    # benchmark("rk4")
    
    energy_histories = {}
    energy = run_demo("verlet")
    energy_histories["verlet"] = energy
    
    energy = run_demo("semi_implicit")
    energy_histories["semi_implicit"] = energy
    
    energy = run_demo("rk4")
    energy_histories["rk4"] = energy
    
    plt.figure()
    for energy_history in energy_histories.keys():
        plt.plot(range(len(energy_histories[energy_history])),energy_histories[energy_history], label=f"{energy_history}")
    plt.title("Total Energy Over Time")
    plt.legend()
    plt.xlabel("Frame")
    plt.ylabel("Energy (J)")
    plt.show()
