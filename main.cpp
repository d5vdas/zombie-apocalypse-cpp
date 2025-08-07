#include <iostream>
#include <vector>
#include <queue>
#include <algorithm>
#include <random>
#include <limits>

using namespace std;

using Point = pair<int,int>; // (x,y)

// ---------------- Grid ----------------
struct Cell {
    bool blocked = false;
    double danger = 0.0; // 0..1
};

struct Grid {
    int W,H;
    vector<Cell> a;
    Grid(int w,int h):W(w),H(h),a(w*h) {}

    bool in(int x,int y) const { return x>=0 && x<W && y>=0 && y<H; }
    Cell& at(int x,int y) { return a[y*W+x]; }
    const Cell& at(int x,int y) const { return a[y*W+x]; }
    vector<Point> nbr4(int x,int y) const {
        static int dx[4]={1,-1,0,0}, dy[4]={0,0,1,-1};
        vector<Point> nb;
        for(int i=0;i<4;i++){ int nx=x+dx[i], ny=y+dy[i]; if(in(nx,ny)) nb.push_back({nx,ny}); }
        return nb;
    }
    void decay(double f){ for(auto &c:a) c.danger = max(0.0, c.danger*f); }
};

// -------------- Pathfinding --------------
vector<Point> reconstruct(Point s, Point t, const vector<int>& par, int W){
    vector<Point> path;
    int k = t.second*W + t.first;
    if(par[k]==-2) return path; // unreachable
    while(k!=-1){
        path.push_back({k%W, k/W});
        k = par[k];
    }
    reverse(path.begin(), path.end());
    return path;
}

vector<Point> bfs_path(const Grid& g, Point s, Point t, double dangerCap = 0.5){
    int W=g.W, H=g.H, N=W*H;
    vector<int> par(N,-2); // -2=unseen
    queue<Point> q;
    auto idx=[&](Point p){return p.second*W+p.first;};
    if(g.at(s.first,s.second).blocked) return {};
    par[idx(s)] = -1; q.push(s);
    while(!q.empty()){
        auto [x,y]=q.front(); q.pop();
        if(Point{x,y}==t) break;
        for(auto nb: g.nbr4(x,y)){
            int nx=nb.first, ny=nb.second, id=idx(nb);
            if(par[id]!=-2) continue;
            const Cell& c = g.at(nx,ny);
            if(c.blocked || c.danger>=dangerCap) continue;
            par[id] = idx({x,y});
            q.push(nb);
        }
    }
    return reconstruct(s,t,par,W);
}

vector<Point> dijkstra_path(const Grid& g, Point s, Point t){
    int W=g.W, H=g.H, N=W*H;
    const double INF = numeric_limits<double>::infinity();
    vector<double> dist(N, INF);
    vector<int> par(N, -2);
    auto idx=[&](Point p){return p.second*W+p.first;};

    using State = pair<double,Point>;
    priority_queue<State, vector<State>, greater<State>> pq;

    if(g.at(s.first,s.second).blocked) return {};
    dist[idx(s)] = 0; par[idx(s)] = -1; pq.push({0,s});

    while(!pq.empty()){
        auto [d,u]=pq.top(); pq.pop();
        if(d!=dist[idx(u)]) continue;
        if(u==t) break;
        for(auto v: g.nbr4(u.first,u.second)){
            const Cell& c = g.at(v.first,v.second);
            if(c.blocked) continue;
            double w = 1.0 + c.danger; // avoid danger
            int vi = idx(v);
            if(dist[vi] > d + w){
                dist[vi] = d + w;
                par[vi] = idx(u);
                pq.push({dist[vi], v});
            }
        }
    }
    return reconstruct(s,t,par,W);
}

// -------------- Entities & Sim --------------
struct Sim {
    Grid g;
    vector<Point> zombies;
    vector<Point> survivors;
    Point exitCell{0,0};  // goal

    mt19937 rng{random_device{}()};

    Sim(int W,int H): g(W,H) {}

    void spawnZombie(int x,int y){ if(g.in(x,y)) zombies.push_back({x,y}); }
    void spawnSurvivor(int x,int y){ if(g.in(x,y)) survivors.push_back({x,y}); }
    void block(int x,int y){ if(g.in(x,y)) g.at(x,y).blocked=true; }
    void setDanger(int x,int y,double d){ if(g.in(x,y)) g.at(x,y).danger = min(1.0,max(0.0,d)); }

    // very simple zombie AI: random valid neighbor (prefer moving toward nearest survivor if any)
    void moveZombies(){
        uniform_int_distribution<int> pick(0,3);
        for(auto &z : zombies){
            auto nbs = g.nbr4(z.first,z.second);
            // heuristic: try step that reduces Manhattan distance to nearest survivor
            auto best = z;
            int bestDist = INT_MAX;
            for(auto s: survivors){
                bestDist = min(bestDist, abs(z.first-s.first)+abs(z.second-s.second));
            }
            bool improved=false;
            for(auto v: nbs){
                if(g.at(v.first,v.second).blocked) continue;
                int dist = INT_MAX;
                for(auto s: survivors)
                    dist = min(dist, abs(v.first-s.first)+abs(v.second-s.second));
                if(dist < bestDist){
                    best = v; improved=true;
                }
            }
            if(!improved){ // random wander
                for(int tries=0; tries<4; ++tries){
                    auto v = nbs[pick(rng)%nbs.size()];
                    if(!g.at(v.first,v.second).blocked){ best = v; break; }
                }
            }
            z = best;
        }
    }

    void moveSurvivors(){
        for(auto &s : survivors){
            auto path = dijkstra_path(g, s, exitCell);
            if(path.size()>1) s = path[1]; // advance one step
        }
    }

    void updateDanger(){
        // zombies increase danger where they are; bleed into neighbors
        for(auto z : zombies){
            Cell &c = g.at(z.first,z.second);
            c.danger = min(1.0, c.danger + 0.2);
            for(auto nb : g.nbr4(z.first,z.second)){
                Cell &b = g.at(nb.first,nb.second);
                b.danger = max(b.danger, c.danger*0.8);
            }
        }
        g.decay(0.98);
    }

    void step(){
        moveZombies();
        moveSurvivors();
        updateDanger();
    }

    void draw() const {
        cout << endl << "=== CITY ("<<g.W<<"x"<<g.H<<") ===" << endl;
        for(int y=0;y<g.H;y++){
            for(int x=0;x<g.W;x++){
                char ch='.';
                if(g.at(x,y).blocked) ch='#';
                if(g.at(x,y).danger > 0.6) ch='!';
                if(Point{x,y}==exitCell) ch='E';
                for(auto z: zombies) if(z.first==x && z.second==y) ch='Z';
                for(auto s: survivors) if(s.first==x && s.second==y) ch='S';
                cout << ch;
            }
            cout << endl;
        }
        cout << "Zombies: " << zombies.size() << " | Survivors: " << survivors.size() << endl;
        cout << "Commands: STEP n | SPAWNZ x y | SPAWNS x y | BLOCK x y | DANGER x y v | EXIT" << endl;
    }
};

// ---------------- Main ----------------
int main(){
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    Sim sim(20, 10);
    // demo setup
    sim.exitCell = {0,0};
    sim.spawnSurvivor(19,9);
    sim.spawnSurvivor(18,8);
    sim.spawnZombie(10,5);
    sim.block(5,5);
    sim.block(5,6);
    sim.block(5,7);

    sim.draw();
    while(true){
        string cmd; 
        if(!(cin>>cmd)) break;

        if(cmd=="STEP"){
            int n; cin>>n;
            for(int i=0;i<n;i++) sim.step();
            sim.draw();
        } else if(cmd=="SPAWNZ"){
            int x,y; cin>>x>>y; sim.spawnZombie(x,y); sim.draw();
        } else if(cmd=="SPAWNS"){
            int x,y; cin>>x>>y; sim.spawnSurvivor(x,y); sim.draw();
        } else if(cmd=="BLOCK"){
            int x,y; cin>>x>>y; sim.block(x,y); sim.draw();
        } else if(cmd=="DANGER"){
            int x,y; double v; cin>>x>>y>>v; sim.setDanger(x,y,v); sim.draw();
        } else if(cmd=="EXIT"){
            cout << "bye" << endl;
            break;
        } else {
            cout << "unknown cmd" << endl;
        }
    }
    return 0;
}
