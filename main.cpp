#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <queue>
#include <unordered_set>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <sstream>

using namespace std;
#define vf vector<float>

//euclidean distance used
float distance(const vf &a, const vf &b){
    float dist=0.0f;
    for(size_t i=0; i<a.size(); i++){
        float diff=a[i]-b[i];
        dist+=diff*diff;
    }
    return dist;
}

struct Node{
    int id;
    vf data;
    vector<vector<int>> neighbours;

    Node(int node_id, vf node_data, int max_layer)
        : id(node_id), data(node_data) {
        neighbours.resize(max_layer+1);
    }
};

class HNSW{
    private:
        vector<Node> nodes;
        int ep_node_id;
        int max_layer;

        //hyperparameters
        int M; //max no. of connections a node can have in any given layer above layer 0
        int M_max0; //max no. of connections a node can have in bottom layer (usually 2*M)
        float m_L; //probability multiplier for level generation 

        default_random_engine generator;
        uniform_real_distribution<double> distribution;

    public:
        HNSW(int m_connections): ep_node_id(-1), max_layer(0), M(m_connections) {
            M_max0 = 2*M;
            m_L = 1.0f/log(M);
            distribution = uniform_real_distribution(0.0, 1.0);

            random_device rd;
            generator.seed(rd());
        }

        int generate_random_layer(){
            double r = distribution(generator);
            int layer = (int)(-log(r)*m_L);
            return layer;
        }

        void print_stats(){
            cout<<"Total Nodes: "<<nodes.size()<<"\n";
            cout<<"Max Graph Layers: "<<max_layer<<"\n";
            if(ep_node_id != -1){
                cout<<"Entry Point ID: "<<ep_node_id<<"\n";
            }
        }

        priority_queue<pair<float, int>> search_layer(
            const vf &query_data,
            int entry_node_id,
            int ef,
            int layer
        ){
            unordered_set<int> visited;
            visited.insert(entry_node_id);

            //max heap (keeps top 'ef' closest nodes to our query which are already explored)
            priority_queue<pair<float, int>> top_candidates;

            //min heap (keeps nodes closest to our query to be explored at the top)
            priority_queue<
                pair<float, int>,
                vector<pair<float, int>>,
                greater<pair<float, int>>
            > candidates;

            float initial_dist = distance(query_data, nodes[entry_node_id].data);

            candidates.push({initial_dist, entry_node_id});
            top_candidates.push({initial_dist, entry_node_id});

            //graph traversal (BFS)
            while(!candidates.empty()){
                auto curr = candidates.top();
                float curr_dist=curr.first;
                int curr_id=curr.second;
                candidates.pop();

                //early stop condition
                if(curr_dist>top_candidates.top().first) break;

                for(int neighbour_id: nodes[curr_id].neighbours[layer]){
                    if(visited.find(neighbour_id)==visited.end()){
                        visited.insert(neighbour_id);

                        float neighbour_dist = distance(query_data, nodes[neighbour_id].data);
                        if(top_candidates.size()<ef || neighbour_dist<top_candidates.top().first){
                            top_candidates.push({neighbour_dist, neighbour_id});
                            candidates.push({neighbour_dist, neighbour_id});

                            if(top_candidates.size()>ef) top_candidates.pop();
                        }
                    }
                }
            }

            return top_candidates;
        }

        //used when a node has more than required number of connections in a layer
        void shrink_connections(int target_node_id, int layer, int max_m){
            auto& neighbours = nodes[target_node_id].neighbours[layer];

            if(neighbours.size()<max_m) return;

            vector<pair<float, int>> v;
            v.reserve(neighbours.size());   

            for(int neighbour_id: neighbours){
                float dist = distance(nodes[target_node_id].data, nodes[neighbour_id].data);
                v.push_back({dist, neighbour_id});
            }

            sort(v.begin(), v.end());

            neighbours.clear();
            for(int i=0; i<max_m; i++){
                neighbours.push_back(v[i].second);
            }
        }

        void insert(int new_node_id, const vf &new_vector){
            int node_layer = generate_random_layer();

            Node new_node(new_node_id, new_vector, node_layer);
            nodes.push_back(new_node);

            if(ep_node_id==-1){
                ep_node_id=new_node_id;
                max_layer=node_layer;
                return;
            }

            int curr=ep_node_id;
            float min_dist = distance(new_vector, nodes[curr].data);

            //Phase 1
            //the drop (From top layer down to the node_layer)

            for(int curr_layer=max_layer; curr_layer>node_layer; curr_layer--){
                bool changed=true;

                while(changed){
                    changed=false;
                    for(int neighbour_id: nodes[curr].neighbours[curr_layer]){
                        float dist=distance(new_vector, nodes[neighbour_id].data);
                        if(dist<min_dist){
                            min_dist=dist;
                            curr=neighbour_id;
                            changed=true;
                        }
                    }
                }
            }

            //Phase 2
            //the stitch (from node_layer to layer 0)

            for(int curr_layer=min(node_layer, max_layer); curr_layer>=0; curr_layer--){
                int max_m = (curr_layer==0) ? M_max0:M;

                auto top_candidates = search_layer(new_vector, curr, max_m, curr_layer);

                while(!top_candidates.empty()){
                    int neighbor_id = top_candidates.top().second;
                    top_candidates.pop();

                    nodes[new_node_id].neighbours[curr_layer].push_back(neighbor_id);
                    nodes[neighbor_id].neighbours[curr_layer].push_back(new_node_id);

                    if(nodes[neighbor_id].neighbours[curr_layer].size()>max_m){
                        shrink_connections(neighbor_id, curr_layer, max_m);
                    }
                }

                curr = nodes[new_node_id].neighbours[curr_layer].front();
            }

            if(node_layer>max_layer){
                max_layer=node_layer;
                ep_node_id=new_node_id;
            }
        }

        vector<pair<float, int>> search_knn(const vf &query, int k, int ef_search=50){
            if(ep_node_id==-1) {return {};}

            int curr_obj = ep_node_id;
            float min_dist = distance(query, nodes[curr_obj].data);

            //Phase 1
            //fast travel (top layer to layer 1)

            for(int curr_layer=max_layer; curr_layer>0; curr_layer--){
                bool changed=true;

                while(changed){
                    changed=false;
                    for(int neighbour_id: nodes[curr_obj].neighbours[curr_layer]){
                        float dist=distance(nodes[curr_obj].data, nodes[neighbour_id].data);
                        if(dist<min_dist){
                            min_dist=dist;
                            curr_obj=neighbour_id;
                            changed=true;
                        }
                    }
                }
            }

            //Phase 2
            //the broad search (at layer 0)

            int search_width = max(ef_search, k);
            auto top_candidates = search_layer(query, curr_obj, search_width, 0);

            //Phase 3
            //format and return results

            vector<pair<float, int>> results;

            while(!top_candidates.empty()){
                results.push_back(top_candidates.top());
                top_candidates.pop();
            }

            reverse(results.begin(), results.end());
            if(results.size()>k){
                results.resize(k);
            }

            return results;
        }

        pair<float, int> brute_force_search(const vf &query){
            float min_dist=numeric_limits<float>::max();
            int best_id=-1;

            for(const auto& node: nodes){
                float dist=distance(query, node.data);
                if(dist<min_dist){
                    min_dist=dist;
                    best_id=node.id;
                }
            }

            return {min_dist, best_id};
        }

        void save_index(string &filename){
            ofstream out(filename, ios::binary);
            if(!out){
                cerr<<"Error: Could not open file for writing.\n";
                return;
            }

            //write the core metadata 
            out.write(reinterpret_cast<const char*>(&ep_node_id), sizeof(int));
            out.write(reinterpret_cast<const char*>(&max_layer), sizeof(int));
            out.write(reinterpret_cast<const char*>(&M), sizeof(int));

            int total_nodes =  nodes.size();
            out.write(reinterpret_cast<const char*>(&total_nodes), sizeof(int));

            //write each node
            for(const Node& node: nodes){
                out.write(reinterpret_cast<const char*>(&node.id), sizeof(int));

                //write the raw vector data
                int data_size = node.data.size();
                out.write(reinterpret_cast<const char*>(&data_size), sizeof(int));
                out.write(reinterpret_cast<const char*>(node.data.data()), data_size*sizeof(float));

                //write the graph connections
                int num_layers=node.neighbours.size();
                out.write(reinterpret_cast<const char*>(&num_layers), sizeof(int));

                for(int layer=0; layer<num_layers; layer++){
                    int num_connections = node.neighbours[layer].size();
                    out.write(reinterpret_cast<const char*>(&num_connections), sizeof(int));

                    if(num_connections>0){
                        out.write(reinterpret_cast<const char*>(node.neighbours[layer].data()), num_connections*sizeof(int));
                    }
                }
            }

            out.close();
            cout<<"Index Successfully Saved To: "<<filename<<"\n";
        }

        void load_index(const string& filename){
            ifstream in(filename, ios::binary);

            if(!in){
                cerr<<"Error: Could not open file for reading\n";
                return;
            }

            //read core metadata
            in.read(reinterpret_cast<char*>(&ep_node_id), sizeof(int));
            in.read(reinterpret_cast<char*>(&max_layer), sizeof(int));
            in.read(reinterpret_cast<char*>(&M), sizeof(int));

            //re-calculate the constants based on loaded M
            M_max0=2*M;
            m_L=1.0f/log(M);

            int total_nodes;
            in.read(reinterpret_cast<char*>(&total_nodes), sizeof(int));
            
            //guard 1
            if(total_nodes<0 || total_nodes>1000000){
                cerr<<"Critical Error: Binary File is corrupted. Aborting Load\n";
                return;
            }

            //rebuild the nodes vector
            nodes.clear();
            nodes.reserve(total_nodes);

            for(int i=0; i<total_nodes; i++){
                int node_id, data_size;
                in.read(reinterpret_cast<char*>(&node_id), sizeof(int));
                in.read(reinterpret_cast<char*>(&data_size), sizeof(int));

                //guard 2
                if (data_size < 0 || data_size > 10000) {
                    std::cerr << "[CRASH AVERTED] Corrupted data_size at Node " << i << ": " << data_size << "\n";
                    return;
                }

                vf data(data_size);
                in.read(reinterpret_cast<char*>(data.data()), data_size*sizeof(int));

                int num_layers;
                in.read(reinterpret_cast<char*>(&num_layers), sizeof(int));

                //guard 3
                if (num_layers < 0 || num_layers > 100) {
                    std::cerr << "[CRASH AVERTED] Corrupted num_layers at Node " << i << ": " << num_layers << "\n";
                    return;
                }
                Node new_node(node_id, data, num_layers-1);

                for(int layer=0; layer<num_layers; layer++){
                    int num_connections;
                    in.read(reinterpret_cast<char*>(&num_connections), sizeof(int)); 

                    //guard 4
                    if (num_connections < 0 || num_connections > 10000) {
                        std::cerr << "[CRASH AVERTED] Corrupted num_connections at Node " << i << " Layer " << layer << ": " << num_connections << "\n";
                        return;
                    }

                    new_node.neighbours[layer].resize(num_connections);

                    if(num_connections>0){
                        in.read(reinterpret_cast<char*>(new_node.neighbours[layer].data()), num_connections*sizeof(int));
                    }
                }

                nodes.push_back(new_node);
            }

            in.close();
            cout<<"Index Successfully Loaded From: "<<filename<<"\n";
        }
};

vf generate_random_vector(int dimensions, mt19937& gen, uniform_real_distribution<float> &dist){
    vf vec(dimensions);
    for(int i=0; i<dimensions; i++){
        vec[i]=dist(gen);
    }
    return vec;
}

int main(){
    random_device rd;
    mt19937 gen(rd());
    uniform_real_distribution<float> dist(-1.0f, 1.0f);

    //assuming 128-dimensional space
    int d=128;

    HNSW db(16);
    bool is_loaded=false;

    cout << "=========================================\n";
    cout << "      HNSW Vector Database Console       \n";
    cout << "=========================================\n";
    cout << "Type 'HELP' for commands.\n\n";

    //CLI loop

    string input_line;
    while(true){
        cout<<"HNSW-DB> ";
        if(!getline(cin, input_line)) break;

        stringstream ss(input_line);
        string command;
        ss>>command;

        for(auto &c: command) c=toupper(c);

        if(command=="EXIT"||command=="QUIT"){
            cout<<"Shutting Down Database...\n";
            break;
        }
        else if(command=="HELP"){
            cout<<"Available Commands: \n";
            cout<<" BUILD <N>     - Builds a random graph with N vectors.\n";
            cout<<" SAVE <file>   - Saves the current file into a binary file.\n";
            cout<<" LOAD <file>   - Loads a graph from a binary file.\n";
            cout<<" SEARCH <K>    - Generates a random query and finds the top K matches.\n";
            cout<<" STATS         - Shows current graph height and node count.\n";
            cout<<" EXIT          - Closes the application.\n";
        }
        else if(command=="BUILD"){
            int n;
            if(ss>>n && n>0){
                cout<<"Building new index with "<<n<<" vectors...\n";
                db=HNSW(16);

                auto start = chrono::high_resolution_clock::now();
                for(int i=0; i<n; i++){
                    db.insert(i, generate_random_vector(d, gen, dist));
                }
                auto end = chrono::high_resolution_clock::now();
                chrono::duration<double, milli> duration = end-start;

                cout<<"Build complete in "<<duration.count()<<"ms.\n";
                is_loaded=true;
            } else {
                cout<<"Error: Please specify a number. Example: BUILD 10000\n.";
            }
        }
        else if(command=="SAVE"){
            string filename;
            if(ss>>filename){
                if(!is_loaded){
                    cout<<"Error: Database is empty. Nothing to save.\n";
                } else {
                    db.save_index(filename);
                }
            } else {
                cout<<"Error: Please specify a file name. Example: SAVE my_graph.bin.\n";
            }
        }
        else if(command=="LOAD"){
            string filename;
            if(ss>>filename){
                db.load_index(filename);
                is_loaded=true;
            } else {
                cout<<"Error: Please specify a file name. Example: LOAD my_graph.bin.\n";
            }
        }
        else if(command=="SEARCH"){
            int k;
            if(ss>>k && k>0){
                if(!is_loaded){
                    cout << "Error: Database is empty. Please BUILD or LOAD first.\n";
                    continue;
                }

                vf query = generate_random_vector(d, gen, dist);
                
                //HNSW Search
                auto start = chrono::high_resolution_clock::now();
                auto results = db.search_knn(query, k, 50);
                auto end = chrono::high_resolution_clock::now();
                chrono::duration<double, milli> hnsw_time = end-start;

                //Brute force Search
                auto start_bf = chrono::high_resolution_clock::now();
                auto bf_results = db.brute_force_search(query);
                auto end_bf = chrono::high_resolution_clock::now();
                chrono::duration<double, milli> bf_time = end_bf-start_bf;

                //Benchmark Results
                cout<<"\n--- Benchmark Results ---\n";
                cout<<"HNSW Time        : "<<hnsw_time.count()<<"ms.\n";
                cout<<"Brute Force Time : "<<bf_time.count()<<"ms.\n";
                if(hnsw_time.count()>0){
                    cout<<"Speedup      : "<<(bf_time.count()/hnsw_time.count())<<"x Faster.\n\n";
                }

                cout<<"--- Top "<<k<<" Matches ---\n";  
                for(size_t i=0; i<results.size(); i++){
                    cout<<i+1<<". [ID: "<<results[i].second<<"] - Distance: "<<results[i].first<<"\n";
                }

                if(!results.empty() && results[0].second==bf_results.second){
                    cout<<"\n[SUCCESS] HNSW matched the Brute-Force true nearest neighbour\n";
                } else {
                    cout<<"\n[NOTE] True nearest neighbour was ID: "<<bf_results.second<<" (Distance: "<<bf_results.first<<")\n";
                }
            } else {
                cout<<"Error: Please specify how many results to return. Example: SEARCH 5\n";
            }
        }
        else if(command=="STATS"){
            db.print_stats();
        }
        else if(!command.empty()){
            cout<<"Error: Unknown command '"<<command<<"'. Type HELP for options.\n";
        }
    }
}